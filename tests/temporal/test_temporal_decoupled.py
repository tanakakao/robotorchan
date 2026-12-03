from dataclasses import replace

import pytest
import torch
from botorch.sampling.list_sampler import ListSampler
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition.decoupled import qDecoupledKnowledgeGradient
from robotorchan.models.temporal.decoupled import make_temporal_decoupled_model
from robotorchan.optim.temporal_decoupled import optimize_temporal_decoupled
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
    model = make_temporal_decoupled_model(
        archive, decision_time=0.5, fidelity_dims=(2,)
    ).eval()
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
