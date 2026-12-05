"""Nonanticipative forecast context integration for temporal active learning."""

import pytest
import torch
from botorch.models import SingleTaskGP

from robotorchan.acquisition.temporal_active import TemporalConditionalVarianceReduction
from robotorchan.acquisition.temporal_cost import TemporalCostAwareAcquisition
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_active import run_temporal_al


@pytest.mark.parametrize("q", [1, 2])
def test_forecast_al_hides_future_pending_context(q):
    x = torch.tensor([[0.0, 0.1, 0.0], [0.1, 0.8, 1.0], [0.2, 0.5, 0.0]], dtype=torch.double)
    y = x[:, 1:2] + x[:, 2:3]
    bounds = x.new_tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    space = MixedVariableSpace(bounds, categorical_values={2: (0.0, 1.0)})
    reference = x.new_tensor([[0.9, 0.2, 0.0], [0.9, 0.8, 1.0]])
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1, 2]), x.new_tensor([1.0, -0.2]), 0.0),),
    )

    def run(realized):
        seen = []

        def make_acquisition(model, now, target, pending):
            seen.append(pending.clone())
            utility = TemporalConditionalVarianceReduction(
                model, reference, observation_variance=0.05, X_pending=pending
            )
            return TemporalCostAwareAcquisition(utility, cost=lambda z: 1 + z[..., 2])

        result = run_temporal_al(
            x,
            y,
            bounds,
            decision_times=x.new_tensor([0.3, 0.4, 0.65]),
            target_times=x.new_tensor([0.5, 0.6, 0.7]),
            available_times=x.new_tensor([0.8, 0.85, 0.9]),
            initial_available_times=x[:, 0],
            fit_model=lambda a, b, now: SingleTaskGP(a, b),
            make_acquisition=make_acquisition,
            evaluate=lambda z: z[:, 1:2] + z[:, 2:3],
            context_indices=(2,),
            contexts=x.new_tensor([[realized], [1.0], [0.0]]),
            forecast_scenarios=x.new_tensor([[[0.0], [1.0]]] * 3),
            forecast_weights=x.new_tensor([[0.3, 0.7]] * 3),
            variable_space=space,
            constraints=constraints,
            q=q,
            num_candidates=32,
            seed=13,
        )
        return result, seen

    low, low_pending = run(0.0)
    high, high_pending = run(1.0)
    torch.testing.assert_close(low.candidates[:2, :, :2], high.candidates[:2, :, :2])
    torch.testing.assert_close(low.acquisition_values[:2], high.acquisition_values[:2])
    torch.testing.assert_close(low.training_counts, torch.tensor([3, 3, 3]))
    assert [len(p) for p in low_pending] == [0, 0, 2 * q]
    assert torch.all(low_pending[2][:q, 2] == 0.0)
    assert torch.all(high_pending[2][:q, 2] == 1.0)
    assert torch.all(low.candidates[..., 1] >= 0.2 - 1e-6)
    with pytest.raises(ValueError, match="categorical values"):
        run(0.5)
