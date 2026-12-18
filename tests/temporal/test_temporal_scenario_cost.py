import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models import SingleTaskGP

from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_mixed_fidelity import optimize_temporal_mixed_fidelity
from robotorchan.optim.temporal_output_fidelity import optimize_temporal_output_fidelity
from robotorchan.temporal.cost import TemporalScenarioCost
from robotorchan.workflow.cost_budget import CostBudget


def test_joint_scenario_cost_quantile():
    X = torch.zeros(2, 2, 3, dtype=torch.double)
    mask = torch.tensor([[True, False], [False, True]])

    def scenarios(candidate, paid):
        values = candidate.new_tensor([[[1, 0], [0, 3]], [[3, 0], [0, 1]], [[2, 0], [0, 2]]])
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
    torch.testing.assert_close(score, (acq(design.unsqueeze(0)) / estimate.expected).reshape(()))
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


@pytest.mark.parametrize("q", [1, 2])
def test_output_fidelity_mixed_context_and_reservation_lifecycle(q):
    X = torch.tensor([[0.1, 0.2, 0.5, 0, 0], [0.3, 0.8, 1.0, 2, 2]], dtype=torch.double)
    model = SingleTaskGP(X, X[:, 1:2]).eval()
    acq = MaskedUtility(model)
    original = acq.X_evaluation_mask.clone()
    bounds = X.new_tensor([[0, 0, 0.5, 0, 0], [1, 1, 1, 2, 2]])
    space = MixedVariableSpace(bounds, integer_dims=(3,), categorical_values={4: (0, 2)})
    masks = torch.tensor([[True]])
    budget = CostBudget(2.0 * q + 1)
    budget.reserve("pending", 1.0)

    def scenarios(candidate, paid):
        assert torch.all(candidate[..., 0] == 0.6)
        assert torch.all(candidate[..., 3] == candidate[..., 3].round())
        assert torch.all(candidate[..., 4] == 2)
        low = torch.ones_like(candidate[..., 2:3])
        high = torch.where(candidate[..., 2:3] > 0.75, 5.0, 2.0)
        return torch.stack((low, high)).masked_fill(~paid, torch.nan)

    cost = TemporalScenarioCost(scenarios, confidence=1.0)
    kwargs = dict(
        decision_time=0.5,
        evaluation_time=0.6,
        fidelity_dim=2,
        fidelity_levels=X.new_tensor([0.5, 1.0]),
        context_indices=(4,),
        context=X.new_tensor([2]),
        scenario_cost=cost,
        budget=budget,
        variable_space=space,
        q=q,
        num_samples=8,
        seed=19,
    )
    design, mask, fidelity, score, reservation = optimize_temporal_output_fidelity(
        acq, bounds, masks, **kwargs
    )
    assert mask.all()
    assert torch.all(fidelity == 0.5)
    assert torch.all(design[:, 4] == 2)
    assert torch.all(design[:, 3] == design[:, 3].round())
    assert reservation.item() == 2 * q
    assert torch.isfinite(score)
    assert torch.equal(acq.X_evaluation_mask, original)
    assert budget.spent == 0 and budget.reserved == 1
    budget.reserve("selected", reservation.item())
    with pytest.raises(ValueError, match="No affordable feasible"):
        optimize_temporal_output_fidelity(acq, bounds, masks, **kwargs)
    assert torch.equal(acq.X_evaluation_mask, original)
    budget.settle("selected", 1.5 * q)
    assert budget.spent == 1.5 * q and budget.reserved == 1
    with pytest.raises(KeyError):
        budget.settle("selected", 1.5 * q)
    assert budget.spent == 1.5 * q
    with pytest.raises(ValueError, match="distinct"):
        optimize_temporal_output_fidelity(acq, bounds, masks, **{**kwargs, "context_indices": (2,)})
    with pytest.raises(ValueError, match="Time must be continuous"):
        optimize_temporal_output_fidelity(
            acq,
            bounds,
            masks,
            **{**kwargs, "variable_space": MixedVariableSpace(bounds, integer_dims=(0,))},
        )


@pytest.mark.parametrize(
    "optimizer", [optimize_temporal_mixed_fidelity, optimize_temporal_output_fidelity]
)
@pytest.mark.parametrize("fail", [False, True])
def test_signed_cost_and_mask_restoration(optimizer, fail):
    X = torch.tensor([[0.1, 0.2, 0.5], [0.3, 0.8, 1.0]], dtype=torch.double)
    model = SingleTaskGP(X, X[:, 1:2]).eval()

    class NegativeUtility(MaskedUtility):
        def forward(self, X):
            if fail:
                raise RuntimeError("utility failed")
            return X.new_full(X.shape[:-2], -2.0)

    acq = NegativeUtility(model)
    original = acq.X_evaluation_mask
    budget = CostBudget(10)
    masks = torch.tensor([[True]])
    kwargs = dict(
        decision_time=0.5,
        evaluation_time=0.6,
        fidelity_dim=2,
        fidelity_levels=X.new_tensor([0.5, 1.0]),
        output_costs=X.new_tensor([[1.0], [3.0]]),
        budget=budget,
        q=2,
        num_samples=4,
        seed=13,
    )
    bounds = X.new_tensor([[0, 0, 0.5], [1, 1, 1]])
    if fail:
        with pytest.raises(RuntimeError, match="utility failed"):
            optimizer(acq, bounds, masks, **kwargs)
    else:
        result = optimizer(acq, bounds, masks, **kwargs)
        score, reservation = result[-2:]
        torch.testing.assert_close(score, X.new_tensor(-4.0))
        torch.testing.assert_close(reservation, X.new_tensor(2.0))
    assert acq.X_evaluation_mask is original
    assert budget.spent == budget.reserved == 0
