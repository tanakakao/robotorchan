import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models import SingleTaskGP

from robotorchan.optim.temporal_mixed_fidelity import optimize_temporal_mixed_fidelity
from robotorchan.optim.temporal_output_fidelity import optimize_temporal_output_fidelity
from robotorchan.temporal.cost import TemporalScenarioCost
from robotorchan.workflow.cost_budget import CostBudget


def test_joint_scenario_cost_quantile():
    X = torch.zeros(2, 2, 3, dtype=torch.double)
    mask = torch.tensor([[True, False], [False, True]])

    def scenarios(candidate, paid):
        values = candidate.new_tensor(
            [[[1, 0], [0, 3]], [[3, 0], [0, 1]], [[2, 0], [0, 2]]]
        )
        values = values.masked_fill(~paid, torch.nan)
        return values[:, None].expand(-1, len(candidate), -1, -1)

    estimate = TemporalScenarioCost(scenarios, confidence=1.0)(X, mask)
    torch.testing.assert_close(estimate.expected, X.new_full((2,), 4.0))
    torch.testing.assert_close(estimate.reservation, X.new_full((2,), 4.0))


class MaskedUtility(AcquisitionFunction):
    def __init__(self, model):
        super().__init__(model)
        self.register_buffer("X_evaluation_mask", torch.tensor([[True]]))

    def forward(self, X):
        return (X[..., 1] + 1).sum(dim=-1)


@pytest.mark.parametrize(
    "optimizer", [optimize_temporal_mixed_fidelity, optimize_temporal_output_fidelity]
)
def test_scenario_budget_and_expected_cost_ranking(optimizer):
    X = torch.tensor([[0.1, 0.2, 0.5], [0.3, 0.8, 1.0]], dtype=torch.double)
    model = SingleTaskGP(X, X[:, 1:2]).eval()
    acq = MaskedUtility(model)
    original = acq.X_evaluation_mask.clone()
    bounds = X.new_tensor([[0, 0, 0.5], [1, 1, 1]])
    masks = torch.tensor([[True]])
    budget = CostBudget(4.0)
    budget.reserve("pending", 1.0)

    def scenarios(candidate, paid):
        low = 1 + candidate[..., 1:2] / 4
        high = torch.where(candidate[..., 2:3] > 0.75, 5.0, 2 * low)
        return torch.stack((low, low, high)).masked_fill(~paid, torch.nan)

    cost = TemporalScenarioCost(scenarios, confidence=1.0)
    result = optimizer(
        acq,
        bounds,
        masks,
        decision_time=0.5,
        evaluation_time=0.6,
        fidelity_dim=2,
        fidelity_levels=X.new_tensor([0.5, 1.0]),
        scenario_cost=cost,
        budget=budget,
        q=1,
        num_samples=8,
        seed=19,
    )
    if optimizer is optimize_temporal_output_fidelity:
        design, mask, fidelity, score, reservation = result
        design = design.clone()
        design[:, 2] = fidelity[:, 0]
    else:
        design, mask, score, reservation = result
    torch.testing.assert_close(design[:, 2], X.new_tensor([0.5]))
    estimate = cost(design.unsqueeze(0), mask)
    torch.testing.assert_close(reservation, estimate.reservation.reshape(()))
    torch.testing.assert_close(
        score, (acq(design.unsqueeze(0)) / estimate.expected).reshape(())
    )
    assert reservation.item() <= budget.remaining
    assert reservation.item() > estimate.expected.item()
    assert budget.spent == 0 and budget.reserved == 1
    assert torch.equal(acq.X_evaluation_mask, original)


def test_invalid_selected_scenario_cost():
    X = torch.zeros(1, 2, dtype=torch.double)
    mask = torch.tensor([[True]])
    cost = TemporalScenarioCost(lambda candidate, paid: candidate.new_zeros(1, 1, 1))
    with pytest.raises(ValueError, match="finite and positive"):
        cost(X, mask)
