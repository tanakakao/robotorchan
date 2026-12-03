from dataclasses import replace

import pytest
import torch
from botorch.sampling.list_sampler import ListSampler
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition.decoupled import (
    qDecoupledExpectedPredictiveInformationGain,
    qDecoupledKnowledgeGradient,
)
from robotorchan.acquisition.temporal_decoupled import TemporalDecoupledInformationGain
from robotorchan.models.temporal.decoupled import make_temporal_decoupled_model
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.temporal_decoupled import optimize_temporal_decoupled
from robotorchan.optim.temporal_mixed_fidelity import optimize_temporal_mixed_fidelity
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory
from robotorchan.workflow.cost_budget import CostBudget


def history():
    X = torch.tensor(
        [[0.1, 0.2, 0.5], [0.2, 0.8, 1.0], [0.3, 0.4, 0.5], [0.4, 0.6, 1.0]],
        dtype=torch.double,
    )
    Y = torch.stack((X[:, 1], 1 - X[:, 1]), -1)
    mask = torch.tensor([[True, True], [True, True], [True, False], [True, True]])
    Y[~mask] = torch.nan
    arrival = X.new_tensor([[0.1, 0.1], [0.2, 0.2], [0.3, 0.0], [0.4, 0.8]])
    return TemporalEvaluationHistory(
        X=X,
        Y=Y,
        mask=mask,
        start_times=X[:, 0] - 0.05,
        end_times=X[:, 0],
        arrival_times=arrival,
        costs=mask.to(X),
    )


@pytest.mark.parametrize("fidelity_dims", [(), (2,)])
def test_resolved_history_models(fidelity_dims):
    archive = history()
    clock = 0.5
    assert archive.resolved(clock).sum(0).tolist() == [4, 2]
    pending, mask = archive.pending(clock)
    torch.testing.assert_close(pending, archive.X[-1:])
    assert mask.tolist() == [[False, True]]
    hidden = archive.Y.clone()
    hidden[-1, 1] = 10000
    changed = replace(archive, Y=hidden)
    first = make_temporal_decoupled_model(
        archive, decision_time=clock, fidelity_dims=fidelity_dims
    ).eval()
    second = make_temporal_decoupled_model(
        changed, decision_time=clock, fidelity_dims=fidelity_dims
    ).eval()
    query = archive.X.new_tensor([[0.7, 0.5, 1.0]])
    torch.testing.assert_close(first.posterior(query).mean, second.posterior(query).mean)
    assert first.posterior(query).mean.shape == (1, 2)
    assert len(archive.training_data(1, 0.8)[0]) == 3


def test_temporal_masked_multifidelity_kg_budget():
    archive = history()
    model = make_temporal_decoupled_model(archive, decision_time=0.5, fidelity_dims=(2,)).eval()
    X = archive.X
    bounds = X.new_tensor([[0, 0, 0.5], [1, 1, 1]])
    target = X.new_tensor([[0.9, 0.2, 1.0], [0.9, 0.8, 1.0]])
    masks = torch.tensor([[True, False], [False, True], [True, True]])
    acq = qDecoupledKnowledgeGradient(
        model,
        target,
        X.new_tensor([0.5, 0.5]),
        ListSampler(
            SobolQMCNormalSampler(torch.Size([4]), seed=2),
            SobolQMCNormalSampler(torch.Size([4]), seed=3),
        ),
        masks[:1],
        target_fidelities={2: 1.0},
    )
    budget = CostBudget(3.0)
    budget.reserve("existing", 1.0)
    candidate, mask, value, cost = optimize_temporal_decoupled(
        acq,
        bounds,
        masks,
        decision_time=0.5,
        evaluation_time=0.6,
        fidelity_dim=2,
        fidelity_levels=X.new_tensor([0.5, 1.0]),
        output_costs=X.new_tensor([[1, 2], [4, 8]]),
        budget=budget,
        optimizer="sobol",
        raw_samples=4,
        optimizer_options={"num_samples": 4},
        seed=7,
    )
    torch.testing.assert_close(candidate[:, 0], X.new_tensor([0.6]))
    torch.testing.assert_close(candidate[:, 2], X.new_tensor([0.5]))
    torch.testing.assert_close(cost, (mask.to(X) * X.new_tensor([1, 2])).sum())
    assert torch.isfinite(value).all()
    assert budget.spent == 0 and budget.reserved == 1
    assert torch.equal(acq.X_evaluation_mask, masks[:1])
    budget.reserve("new", cost.item())
    budget.settle("new", cost.item())
    assert budget.spent == cost.item()
    assert budget.reserved == 1


def deadline_information(archive, deadline):
    model = make_temporal_decoupled_model(archive, decision_time=0.5, fidelity_dims=(2,)).eval()
    X = archive.X
    target = X.new_tensor([[0.9, 0.2, 1.0], [0.9, 0.8, 1.0]])
    base = qDecoupledExpectedPredictiveInformationGain(
        model,
        target,
        torch.tensor([[True, True]]),
        X.new_tensor([0.01, 0.01]),
    )

    def arrival(candidate):
        return candidate[..., 0, None] + candidate.new_tensor([0.05, 0.2])

    return TemporalDecoupledInformationGain(
        base, archive, decision_time=0.5, deadline=deadline, arrival=arrival
    )


@pytest.mark.parametrize("deadline", [0.7, 0.9])
def test_deadline_information(deadline):
    archive = history()
    acq = deadline_information(archive, deadline)
    X = archive.X.new_tensor([[[0.6, 0.3, 0.5]], [[0.6, 0.7, 1.0]]])
    first, second = acq.information.components
    expected = 0.5 * first(X)
    if deadline == 0.9:
        pending = archive.X[-1:].expand(len(X), -1, -1)
        expected = expected + 0.5 * (second(torch.cat((pending, X), -2)) - second(pending))
    torch.testing.assert_close(acq(X), expected)
    assert (acq(X) >= -1e-10).all()
    changed = archive.Y.clone()
    changed[-1, 1] = 10000
    other = deadline_information(replace(archive, Y=changed), deadline)
    torch.testing.assert_close(acq(X), other(X))
    acq.X_evaluation_mask = torch.tensor([[False, True]])
    if deadline == 0.7:
        torch.testing.assert_close(acq(X), X.new_zeros(len(X)))


def test_joint_fidelity_deadline_search():
    archive = history()
    acq = deadline_information(archive, 0.9)
    X = archive.X
    masks = torch.tensor([[True, False], [False, True]])
    original = acq.X_evaluation_mask.clone()
    budget = CostBudget(5.0)
    budget.reserve("pending", 1.0)
    # Exactly one high fidelity measurement across two candidate rows.
    constraints = CandidateConstraints(
        equality_constraints=((torch.tensor([[0, 2], [1, 2]]), X.new_ones(2), 1.5),)
    )
    costs = X.new_tensor([[1, 1], [3, 3]])
    kwargs = {
        "decision_time": 0.5,
        "evaluation_time": 0.6,
        "fidelity_dim": 2,
        "fidelity_levels": X.new_tensor([0.5, 1.0]),
        "output_costs": costs,
        "budget": budget,
        "q": 2,
        "num_samples": 4,
        "seed": 5,
        "constraints": constraints,
    }
    candidate, mask, score, cost = optimize_temporal_mixed_fidelity(
        acq, X.new_tensor([[0, 0, 0.5], [1, 1, 1]]), masks, **kwargs
    )
    torch.testing.assert_close(candidate[:, 0], X.new_full((2,), 0.6))
    torch.testing.assert_close(candidate[:, 2].sort().values, X.new_tensor([0.5, 1.0]))
    assert mask.shape == (2, 2) and mask.sum(-1).eq(1).all()
    assert cost.item() == 4.0
    assert torch.equal(acq.X_evaluation_mask, original)
    acq.X_evaluation_mask = mask
    torch.testing.assert_close(score, acq(candidate).reshape(()) / cost)
    acq.X_evaluation_mask = original
    assert budget.spent == 0 and budget.reserved == 1
    budget.reserve("other", 1.0)
    with pytest.raises(ValueError, match="No affordable feasible"):
        optimize_temporal_mixed_fidelity(
            acq, X.new_tensor([[0, 0, 0.5], [1, 1, 1]]), masks, **kwargs
        )
    assert torch.equal(acq.X_evaluation_mask, original)
