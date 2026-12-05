"""Regression tests for nonanticipative dynamic context decisions."""

import pytest
import torch
from botorch.models import SingleTaskGP

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.forecast import make_forecast_logei
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic_loop import run_dynamic_bo


@pytest.mark.parametrize("method,q", [("ucb", 1), ("ei", 1), ("ucb", 2), ("ei", 2)])
def test_forecast_proposal_does_not_use_realized_context(method, q):
    dtype = torch.double
    x = torch.tensor([[0.0, 0.1, 0.0], [0.1, 0.8, 1.0], [0.2, 0.5, 0.5]], dtype=dtype)
    y = (x[:, 1] - x[:, 2]).square().unsqueeze(-1)
    bounds = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=dtype)
    constraints = CandidateConstraints(
        inequality_constraints=(
            (torch.tensor([1, 2]), torch.tensor([1.0, -1.0], dtype=dtype), 0.0),
        ),
    )

    def run(realized):
        return run_dynamic_bo(
            x,
            y,
            bounds,
            torch.tensor([0.3], dtype=dtype),
            torch.tensor([0.4], dtype=dtype),
            lambda z: (z[:, 1] - z[:, 2]).square().unsqueeze(-1),
            context_indices=(2,),
            contexts=torch.tensor([[realized]], dtype=dtype),
            forecast_scenarios=torch.tensor([[[0.1], [0.3]]], dtype=dtype),
            constraints=constraints,
            method=method,
            q=q,
            num_candidates=32,
            fit_steps=2,
            seed=19,
        )

    low, high = run(0.0), run(1.0)
    torch.testing.assert_close(low.candidates[..., :2], high.candidates[..., :2])
    assert torch.all(low.candidates[..., 1] >= 0.3 - 1e-6)
    assert torch.all(low.candidates[..., 2] == 0.0)
    assert torch.all(high.candidates[..., 2] == 1.0)
    assert torch.all(high.training_counts == low.training_counts)


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("maximize", [True, False])
def test_forecast_logei_matches_scenario_aggregation(q, maximize):
    x = torch.tensor([[0.0, 0.0], [0.2, 1.0], [0.7, 0.0], [1.0, 1.0]], dtype=torch.double)
    y = (x[:, :1] + 3 * x[:, 1:]).square()
    model = SingleTaskGP(x, y)
    model.eval()
    reference = x.clone()
    scenarios = x.new_tensor([[0.0], [1.0]])
    weights = x.new_tensor([0.25, 0.75])
    candidate = x.new_tensor([[[0.3, 0.0], [0.6, 0.0]]])[:, :q]
    acquisition = make_forecast_logei(
        model, reference, (1,), scenarios, weights=weights, q=q, maximize=maximize, seed=12
    )
    reversed_acquisition = make_forecast_logei(
        model,
        reference,
        (1,),
        scenarios.flip(0),
        weights=weights.flip(0),
        q=q,
        maximize=maximize,
        seed=12,
    )
    torch.testing.assert_close(acquisition(candidate), reversed_acquisition(candidate))
    if q == 1:
        values = []
        for scenario in scenarios:
            ref = reference.clone()
            ref[:, 1] = scenario
            z = candidate.clone()
            z[..., 1] = scenario
            native = make_dynamic_acquisition(
                model, method="ei", reference_X=ref, maximize=maximize
            )
            values.append(native(z))
        expected = torch.logsumexp(torch.stack(values, dim=-1) + weights.log(), dim=-1)
        torch.testing.assert_close(acquisition(candidate), expected)


def test_forecast_mixed_context_with_delayed_observations():
    x = torch.tensor(
        [[0.0, 0.1, 0.0], [0.1, 0.8, 1.0], [0.2, 0.5, 0.0]], dtype=torch.double
    )
    y = (x[:, 1:] ** 2).sum(dim=-1, keepdim=True)
    bounds = x.new_tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    space = MixedVariableSpace(bounds, categorical_values={2: (0.0, 1.0)})

    def run(realized):
        return run_dynamic_bo(
            x,
            y,
            bounds,
            x.new_tensor([0.3, 0.5]),
            x.new_tensor([0.4, 0.6]),
            lambda z: (z[:, 1:] ** 2).sum(dim=-1, keepdim=True),
            available_times=x.new_tensor([0.7, 0.8]),
            context_indices=(2,),
            contexts=x.new_tensor([[realized], [1.0]]),
            forecast_scenarios=x.new_tensor([[[0.0], [1.0]], [[0.0], [1.0]]]),
            variable_space=space,
            method="ei",
            q=2,
            num_candidates=24,
            fit_steps=2,
            seed=11,
        )

    low, high = run(0.0), run(1.0)
    torch.testing.assert_close(low.candidates[..., :2], high.candidates[..., :2])
    torch.testing.assert_close(low.training_counts, torch.tensor([3, 3]))
    assert torch.all(low.candidates[0, :, 2] == 0.0)
    assert torch.all(high.candidates[0, :, 2] == 1.0)
    with pytest.raises(ValueError, match="categorical values"):
        run(0.5)
