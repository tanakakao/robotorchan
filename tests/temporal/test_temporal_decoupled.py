from dataclasses import replace

import pytest
import torch
from botorch.sampling.list_sampler import ListSampler
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition.decoupled import (
    qDecoupledExpectedPredictiveInformationGain,
    qDecoupledKnowledgeGradient,
)
from robotorchan.acquisition.temporal.decoupled import (
    TemporalDecoupledInformationGain,
    TemporalDecoupledKnowledgeGradient,
)
from robotorchan.configuration import build_component
from robotorchan.models.standard.multi_fidelity import MixedSingleTaskMultiFidelityGP
from robotorchan.models.temporal.decoupled import make_temporal_decoupled_model
from robotorchan.optim import create_optimizer
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_decoupled import optimize_temporal_decoupled
from robotorchan.optim.temporal_mixed_fidelity import optimize_temporal_mixed_fidelity
from robotorchan.optim.temporal_output_fidelity import optimize_temporal_output_fidelity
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
    kwargs = dict(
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
    direct = optimize_temporal_decoupled(acq, bounds, masks, **kwargs)
    configured = create_optimizer("optimize_temporal_decoupled", **kwargs)
    candidate, mask, value, cost = configured(acq, bounds, masks)
    for actual, expected in zip((candidate, mask, value, cost), direct, strict=True):
        torch.testing.assert_close(actual, expected)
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
    configured = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "TemporalDecoupledInformationGain",
            "params": {
                "information": {"$ref": "base"},
                "history": {"$ref": "history"},
                "decision_time": 0.5,
                "deadline": deadline,
                "arrival": {"$ref": "arrival"},
            },
        },
        references={"base": acq.information, "history": archive, "arrival": acq.arrival},
    )
    assert type(configured) is type(acq)
    torch.testing.assert_close(configured(X), acq(X))
    base = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "qDecoupledExpectedPredictiveInformationGain",
            "params": {
                "model": {"$ref": "model"},
                "target_X": [[0.9, 0.2, 1.0], [0.9, 0.8, 1.0]],
                "X_evaluation_mask": [[True, True]],
                "observation_noise": [0.01, 0.01],
                "candidate_noise_functions": [None, None],
            },
        },
        references={"model": acq.model},
    )
    torch.testing.assert_close(base(X), acq.information(X))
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


def output_fidelity_history():
    archive = history()
    return replace(
        archive,
        fidelity_dim=2,
        output_fidelities=archive.X.new_tensor(
            [[0.5, 1.0], [1.0, 0.5], [0.5, torch.nan], [1.0, 0.5]]
        ),
    )


def test_output_specific_training_and_pending():
    archive = output_fidelity_history()
    X = archive.X
    train_X, _ = archive.training_data(1, 0.5)
    torch.testing.assert_close(train_X[:, 2], X.new_tensor([1.0, 0.5]))
    pending, mask = archive.pending(0.5)
    torch.testing.assert_close(pending, X.new_tensor([[0.4, 0.6, 0.5]]))
    assert mask.tolist() == [[False, True]]
    expanded, expanded_mask = archive.expanded_inputs(archive.resolved(0.5))
    assert len(expanded) == 6
    assert expanded_mask.sum(-1).eq(1).all()
    model = make_temporal_decoupled_model(archive, decision_time=0.5, fidelity_dims=(2,)).eval()
    torch.testing.assert_close(model.models[1].train_inputs[0], train_X)
    with pytest.raises(ValueError, match="Output-specific fidelity"):
        make_temporal_decoupled_model(archive, decision_time=0.5)


def kg_samplers(seed):
    return ListSampler(
        SobolQMCNormalSampler(torch.Size([4]), seed=seed),
        SobolQMCNormalSampler(torch.Size([4]), seed=seed + 1),
    )


@pytest.mark.parametrize("deadline", [0.7, 0.9])
def test_deadline_kg_with_output_specific_pending(deadline):
    archive = output_fidelity_history()
    model = make_temporal_decoupled_model(archive, decision_time=0.5, fidelity_dims=(2,)).eval()
    X = archive.X
    target = X.new_tensor([[0.9, 0.2, 1.0], [0.9, 0.8, 1.0]])
    mask = torch.tensor([[True, False], [False, True]])
    weights = X.new_tensor([0.5, 0.5])
    base = qDecoupledKnowledgeGradient(model, target, weights, kg_samplers(11), mask)

    def arrival(candidate):
        return candidate[..., 0, None] + candidate.new_tensor([0.05, 0.2])

    acq = TemporalDecoupledKnowledgeGradient(
        base,
        archive,
        decision_time=0.5,
        deadline=deadline,
        arrival=arrival,
        pending_sampler=kg_samplers(21),
    )
    candidate = X.new_tensor([[[0.6, 0.4, 0.5], [0.6, 0.4, 1.0]]])
    configured = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "TemporalDecoupledKnowledgeGradient",
            "params": {
                "knowledge_gradient": {"$ref": "base"},
                "history": {"$ref": "history"},
                "decision_time": 0.5,
                "deadline": deadline,
                "arrival": {"$ref": "arrival"},
                "pending_sampler": {"$ref": "sampler"},
            },
        },
        references={
            "base": base,
            "history": archive,
            "arrival": arrival,
            "sampler": kg_samplers(21),
        },
    )
    assert type(configured) is type(acq)
    torch.testing.assert_close(configured(candidate), acq(candidate))
    configured_base = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "qDecoupledKnowledgeGradient",
            "params": {
                "model": {"$ref": "model"},
                "decision_X": target.tolist(),
                "weights": weights.tolist(),
                "sampler": {"$ref": "sampler"},
                "X_evaluation_mask": mask.tolist(),
            },
        },
        references={"model": model, "sampler": kg_samplers(11)},
    )
    torch.testing.assert_close(configured_base(candidate), base(candidate))
    if deadline == 0.9:
        pending = X.new_tensor([[0.4, 0.6, 0.5]])
        pending_mask = torch.tensor([[False, True]])
        torch.testing.assert_close(acq.pending_inputs, pending)
        baseline = qDecoupledKnowledgeGradient(
            model, target, weights, kg_samplers(21), pending_mask
        )
        expected_baseline = baseline.expected_terminal_value(pending.unsqueeze(0), pending_mask)
        torch.testing.assert_close(acq.pending_value, expected_baseline.reshape(()))
        joint = torch.cat((pending.unsqueeze(0), candidate), dim=-2)
        joint_mask = torch.cat((pending_mask, mask))
    else:
        assert len(acq.pending_inputs) == 0
        torch.testing.assert_close(acq.pending_value, base.current_value)
        joint, joint_mask = candidate[:, :1], mask[:1]
    expected = base.expected_terminal_value(joint, joint_mask) - acq.pending_value
    torch.testing.assert_close(acq(candidate), expected)
    assert torch.isfinite(expected).all()
    late = candidate.clone()
    late[..., 0] = 0.95
    torch.testing.assert_close(acq(late), X.new_zeros(1))


@pytest.mark.parametrize("q", [1, 2])
def test_output_fidelity_epig_optimization(q):
    archive = output_fidelity_history()
    acq = deadline_information(archive, 0.9)
    X = archive.X
    original = acq.X_evaluation_mask.clone()
    # Only one fidelity combination is affordable for both outputs.
    costs = X.new_tensor([[1, 5], [5, 1]])
    budget = CostBudget(2.0 * q + 1)
    budget.reserve("pending", 1.0)
    masks = torch.tensor([[True, True]])
    bounds = X.new_tensor([[0, 0, 0.5], [1, 1, 1]])
    design, mask, fidelity, score, cost = optimize_temporal_output_fidelity(
        acq,
        bounds,
        masks,
        decision_time=0.5,
        evaluation_time=0.6,
        fidelity_dim=2,
        fidelity_levels=X.new_tensor([0.5, 1.0]),
        output_costs=costs,
        budget=budget,
        q=q,
        num_samples=4,
        seed=17,
    )
    torch.testing.assert_close(design[:, 0], X.new_full((q,), 0.6))
    torch.testing.assert_close(fidelity, X.new_tensor([[0.5, 1.0]]).expand(q, -1))
    assert mask.all() and cost.item() == 2 * q
    assert torch.equal(acq.X_evaluation_mask, original)
    rows, outputs = torch.where(mask)
    expanded = design[rows].clone()
    expanded[:, 2] = fidelity[rows, outputs]
    acq.X_evaluation_mask = torch.eye(2, dtype=torch.bool)[outputs]
    torch.testing.assert_close(score, acq(expanded).reshape(()) / cost)
    acq.X_evaluation_mask = original
    assert budget.spent == 0 and budget.reserved == 1


@pytest.mark.parametrize("q", [1, 2])
def test_mixed_design_fidelity_information_budget(q):
    original = history()
    X = torch.cat((original.X, original.X.new_tensor([[0, 0], [1, 2], [2, 0], [1, 2]])), -1)
    archive = replace(original, X=X)
    model = make_temporal_decoupled_model(
        archive, decision_time=0.5, fidelity_dims=(2,), cat_dims=(4,)
    ).eval()
    assert all(isinstance(member, MixedSingleTaskMultiFidelityGP) for member in model.models)
    hidden = archive.Y.clone()
    hidden[-1, 1] = 10000
    other = make_temporal_decoupled_model(
        replace(archive, Y=hidden), decision_time=0.5, fidelity_dims=(2,), cat_dims=(4,)
    ).eval()
    target = X.new_tensor([[0.9, 0.2, 1, 0, 0], [0.9, 0.8, 1, 2, 2]])
    torch.testing.assert_close(model.posterior(target).mean, other.posterior(target).mean)
    masks = torch.tensor([[True, False], [False, True]])
    acquisition = qDecoupledExpectedPredictiveInformationGain(
        model, target, masks[:1], X.new_tensor([0.01, 0.01])
    )
    bounds = X.new_tensor([[0, 0, 0.5, 0, 0], [1, 1, 1, 2, 2]])
    space = MixedVariableSpace(bounds, integer_dims=(3,), categorical_values={4: (0, 2)})
    budget = CostBudget(q + 1.0)
    budget.reserve("pending", 1.0)
    candidate, mask, score, cost = optimize_temporal_mixed_fidelity(
        acquisition,
        bounds,
        masks,
        decision_time=0.5,
        evaluation_time=0.6,
        fidelity_dim=2,
        fidelity_levels=X.new_tensor([0.5, 1.0]),
        output_costs=X.new_tensor([[1, 1], [3, 3]]),
        budget=budget,
        variable_space=space,
        q=q,
        num_samples=8,
        seed=23,
    )
    torch.testing.assert_close(candidate[:, 0], X.new_full((q,), 0.6))
    assert torch.all(candidate[:, 2] == 0.5)
    assert torch.all(candidate[:, 3] == candidate[:, 3].round())
    assert torch.all((candidate[:, 4] == 0) | (candidate[:, 4] == 2))
    assert mask.sum(-1).eq(1).all()
    assert cost.item() == q
    assert torch.isfinite(score).all()
    assert torch.equal(acquisition.X_evaluation_mask, masks[:1])
    assert budget.spent == 0 and budget.reserved == 1
    with pytest.raises(ValueError, match="Categorical dimensions must exclude"):
        make_temporal_decoupled_model(archive, decision_time=0.5, fidelity_dims=(2,), cat_dims=(2,))


@pytest.mark.parametrize("q", [1, 2])
def test_mixed_fidelity_fixed_context_contract(q):
    archive = history()
    X = archive.X
    acq = deadline_information(archive, 0.9)
    bounds = X.new_tensor([[0, 0, 0.5], [1, 1, 1]])
    masks = torch.tensor([[True, False], [False, True]])
    budget = CostBudget(q + 1.0)
    budget.reserve("pending", 1.0)
    kwargs = dict(
        decision_time=0.5,
        evaluation_time=0.6,
        fidelity_dim=2,
        fidelity_levels=X.new_tensor([0.5, 1.0]),
        output_costs=X.new_tensor([[1, 1], [3, 3]]),
        budget=budget,
        context_indices=(1,),
        context=X.new_tensor([0.4]),
        q=q,
        num_samples=4,
        seed=23,
    )
    points, mask, score, cost = optimize_temporal_mixed_fidelity(acq, bounds, masks, **kwargs)
    torch.testing.assert_close(points[:, 0], X.new_full((q,), 0.6))
    torch.testing.assert_close(points[:, 1], X.new_full((q,), 0.4))
    torch.testing.assert_close(points[:, 2], X.new_full((q,), 0.5))
    assert mask.sum(-1).eq(1).all()
    assert torch.isfinite(score)
    assert cost.item() == q
    assert budget.spent == 0 and budget.reserved == 1
    with pytest.raises(ValueError, match="distinct"):
        optimize_temporal_mixed_fidelity(acq, bounds, masks, **{**kwargs, "context_indices": (2,)})
    with pytest.raises(ValueError, match="Time must be continuous"):
        optimize_temporal_mixed_fidelity(
            acq,
            bounds,
            masks,
            variable_space=MixedVariableSpace(bounds, integer_dims=(0,)),
            **kwargs,
        )


@pytest.mark.parametrize(
    "optimizer", [optimize_temporal_mixed_fidelity, optimize_temporal_output_fidelity]
)
def test_deadline_information_does_not_waive_paid_output_cost(optimizer):
    archive = history()
    X = archive.X
    acq = deadline_information(archive, 0.7)
    masks = torch.tensor([[True, True]])
    original = acq.X_evaluation_mask.clone()
    bounds = X.new_tensor([[0, 0, 0.5], [1, 1, 1]])
    budget = CostBudget(4.0)
    budget.reserve("pending", 1.0)
    kwargs = dict(
        decision_time=0.5,
        evaluation_time=0.6,
        fidelity_dim=2,
        fidelity_levels=X.new_tensor([0.5]),
        output_costs=X.new_tensor([[1, 2]]),
        budget=budget,
        num_samples=4,
        seed=17,
    )
    result = optimizer(acq, bounds, masks, **kwargs)
    configured = create_optimizer(optimizer.__name__, **kwargs)
    actual = configured(acq, bounds, masks)
    for value, expected in zip(actual, result, strict=True):
        torch.testing.assert_close(value, expected, equal_nan=True)
    if optimizer is optimize_temporal_output_fidelity:
        design, paid, fidelity, score, cost = result
        rows, outputs = torch.where(paid)
        points = design[rows].clone()
        points[:, 2] = fidelity[rows, outputs]
        paid_expanded = torch.eye(2, dtype=torch.bool)[outputs]
    else:
        points, paid, score, cost = result
        paid_expanded = paid
    assert paid.all()
    assert cost.item() == 3.0
    assert budget.spent == 0 and budget.reserved == 1
    assert torch.equal(acq.X_evaluation_mask, original)
    acq.X_evaluation_mask = paid_expanded
    timely = acq.timely_mask(points)
    assert timely.sum().item() == 1
    assert timely[..., 0].any() and not timely[..., 1].any()
    torch.testing.assert_close(score, acq(points).reshape(()) / cost)
    acq.X_evaluation_mask = original
    budget.reserve("new", cost.item())
    with pytest.raises(ValueError, match="No affordable feasible"):
        optimizer(acq, bounds, masks, **kwargs)
    assert torch.equal(acq.X_evaluation_mask, original)
    budget.settle("new", cost.item())
    assert budget.spent == 3.0 and budget.reserved == 1.0


def test_deadline_pending_launch_and_inclusive_clock_boundaries():
    archive = history()
    X = archive.X
    future_X = X.new_tensor([[0.6, 0.9, 0.5]])
    future = replace(
        archive,
        X=torch.cat((X, future_X)),
        Y=torch.cat((archive.Y, X.new_tensor([[1000, -1000]]))),
        mask=torch.cat((archive.mask, torch.tensor([[True, True]]))),
        start_times=torch.cat((archive.start_times, X.new_tensor([0.55]))),
        end_times=torch.cat((archive.end_times, X.new_tensor([0.6]))),
        arrival_times=torch.cat((archive.arrival_times, X.new_tensor([[0.7, 0.8]]))),
        costs=torch.cat((archive.costs, X.new_ones((1, 2)))),
    )
    acq = deadline_information(archive, 0.8)
    other = deadline_information(future, 0.8)
    torch.testing.assert_close(acq.pending_inputs, other.pending_inputs)
    assert torch.equal(acq.pending_mask, other.pending_mask)
    assert acq.pending_mask.tolist() == [[False, True]]
    points = X.new_tensor([[[0.6, 0.4, 0.5]]])
    torch.testing.assert_close(acq(points), other(points))
    assert acq.timely_mask(points).all()
    assert future.resolved(0.8)[-1].all()
    assert not future.resolved(0.5)[-1].any()
