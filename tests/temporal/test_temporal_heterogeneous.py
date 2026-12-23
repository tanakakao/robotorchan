from dataclasses import replace

import pytest
import torch

from robotorchan.acquisition.decoupled import (
    qDecoupledActiveLearning,
    qDecoupledParticleKnowledgeGradient,
)
from robotorchan.acquisition.temporal.classification import TemporalClassificationInformationGain
from robotorchan.acquisition.temporal.decoupled import (
    TemporalDecoupledParticleKnowledgeGradient,
    TemporalHeterogeneousInformationGain,
)
from robotorchan.acquisition.temporal.information import TemporalConditionalInformationGain
from robotorchan.configuration import build_component
from robotorchan.models.temporal.heterogeneous import make_temporal_heterogeneous_model
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_active import run_temporal_al
from robotorchan.optim.temporal_decoupled import optimize_temporal_decoupled
from robotorchan.optim.temporal_output_fidelity import optimize_temporal_output_fidelity
from robotorchan.temporal.cost import TemporalScenarioCost
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory
from robotorchan.workflow.cost_budget import CostBudget


def archive():
    X = torch.tensor([[0.1, 0.1], [0.2, 0.4], [0.3, 0.8], [0.4, 0.6]], dtype=torch.double)
    Y = X.new_tensor([[0.1, 0, 0, 0], [0.4, 1, 1, 1], [0.8, 0, 2, 2], [0.6, 1, 1, 2]])
    mask = torch.ones_like(Y, dtype=torch.bool)
    arrivals = X[:, :1].expand_as(Y).clone()
    arrivals[-1, 1:] = X.new_tensor([0.7, 0.8, 0.9])
    return TemporalEvaluationHistory(
        X=X,
        Y=Y,
        mask=mask,
        start_times=X[:, 0],
        end_times=X[:, 0],
        arrival_times=arrivals,
        costs=mask.to(X),
    )


def build(history):
    return make_temporal_heterogeneous_model(
        history,
        decision_time=0.5,
        families=("regression", "binary", "multiclass", "ordinal"),
        num_classes=(None, 2, 3, 3),
        max_inducing=3,
    )


@pytest.mark.parametrize("name", ["TemporalHeterogeneousModel"])
def test_configured_heterogeneous_history(name):
    import json

    from robotorchan.configuration import ConfigurationError

    history = archive()
    descriptor = {
        "version": 1,
        "kind": "model",
        "type": name,
        "params": {
            "history": {"$ref": "history"},
            "decision_time": 0.5,
            "families": ["regression", "binary", "multiclass", "ordinal"],
            "num_classes": [None, 2, 3, 3],
            "max_inducing": 3,
        },
    }
    configured = build_component(
        json.loads(json.dumps(descriptor)), references={"history": history}
    )
    native = build(history)
    assert type(configured) is type(native)
    assert configured.num_outputs == native.num_outputs == 4
    for actual, expected in zip(configured.entries, native.entries, strict=True):
        assert type(actual) is type(expected)
        torch.testing.assert_close(actual.raw_train_X, expected.raw_train_X)
        torch.testing.assert_close(actual.raw_train_Y, expected.raw_train_Y)
    descriptor["params"]["num_classes"] = [None, 2, 3.5, 3]
    with pytest.raises(ConfigurationError, match="integers or null"):
        build_component(descriptor, references={"history": history})
    descriptor["params"]["num_classes"] = [None, 2, 3, 3]
    descriptor["params"]["families"][0] = "unknown"
    with pytest.raises(ConfigurationError, match="observation families"):
        build_component(descriptor, references={"history": history})


def test_heterogeneous_history_and_fit():
    history = archive()
    hidden = history.Y.clone()
    hidden[-1, 1:] = 1000
    model = build(replace(history, Y=hidden))
    assert model.num_outputs == 4
    assert model.entry_num_outputs == (1, 1, 1, 1)
    assert [len(child.raw_train_X) for child in model.entries] == [4, 3, 3, 3]
    query = history.X.new_tensor([[0.8, 0.3], [0.8, 0.7]])
    model[0].fit(optimizer_kwargs={"options": {"maxiter": 2}})
    assert torch.isfinite(model[0].posterior(query).mean).all()
    for j, classes in enumerate((2, 3, 3), start=1):
        model[j].fit(epochs=2)
        probs = model[j].probability_posterior(query).mean
        assert probs.shape == (2, classes)
        torch.testing.assert_close(probs.sum(-1), query.new_ones(2))


@pytest.mark.parametrize("q", [1, 2])
def test_heterogeneous_deadline_information(q):
    history = archive()
    torch.manual_seed(19)
    model = build(history)
    model[0].fit(optimizer_kwargs={"options": {"maxiter": 2}})
    for child in model.entries[1:]:
        child.fit(epochs=2)
    model.eval()
    X = history.X
    target = X.new_tensor([[0.95, 0.2], [0.95, 0.8]])
    mask = torch.ones(q, 4, dtype=torch.bool)

    def arrival(candidate):
        return candidate[..., 0, None] + candidate.new_tensor([0.01, 0.02, 0.1, 0.3])

    acq = TemporalHeterogeneousInformationGain(
        model,
        history,
        target,
        mask,
        X.new_ones(4),
        (0.01, None, None, None),
        decision_time=0.5,
        deadline=0.85,
        arrival=arrival,
        num_samples=16,
    )
    assert acq.pending_mask.tolist() == [[False, True, True, False]]
    candidate = X.new_tensor([[0.6, 0.3], [0.6, 0.7]])[:q].unsqueeze(0)
    configured = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "TemporalHeterogeneousInformationGain",
            "params": {
                "model": {"$ref": "model"},
                "history": {"$ref": "history"},
                "reference_X": target.tolist(),
                "X_evaluation_mask": mask.tolist(),
                "output_weights": [1.0] * 4,
                "observation_variances": [0.01, None, None, None],
                "decision_time": 0.5,
                "deadline": 0.85,
                "arrival": {"$ref": "arrival"},
                "num_samples": 16,
            },
        },
        references={"model": model, "history": history, "arrival": arrival},
    )
    assert type(configured) is type(acq)
    with torch.no_grad():
        acq(candidate)
        configured(candidate)
        torch.manual_seed(21)
        expected = acq(candidate)
        torch.manual_seed(21)
        torch.testing.assert_close(configured(candidate), expected)
    # Initialize posterior caches before comparing identical Monte Carlo draws.
    with torch.no_grad():
        acq(candidate)
        torch.manual_seed(21)
        result = acq(candidate)
    assert result.shape == (1,) and torch.isfinite(result).all()
    assert (result >= 0).all()
    acq.X_evaluation_mask = mask.clone()
    acq.X_evaluation_mask[:, 3] = False
    with torch.no_grad():
        torch.manual_seed(21)
        torch.testing.assert_close(acq(candidate), result)
    late = candidate.clone()
    late[..., 0] = 0.95
    torch.testing.assert_close(acq(late), X.new_zeros(1))
    acq.X_evaluation_mask = mask
    budget = CostBudget(float(q))
    design, paid, score, cost = optimize_temporal_decoupled(
        acq,
        X.new_tensor([[0, 0], [1, 1]]),
        torch.eye(4, dtype=torch.bool),
        decision_time=0.5,
        evaluation_time=0.6,
        output_costs=X.new_ones((1, 4)),
        budget=budget,
        q=q,
        optimizer="sobol",
        raw_samples=4,
        optimizer_options={"num_samples": 4},
        seed=9,
    )
    torch.testing.assert_close(design[:, 0], X.new_full((q,), 0.6))
    assert paid.sum(-1).eq(1).all()
    assert torch.isfinite(score).all() and cost.item() == q
    assert budget.spent == 0 and budget.reserved == 0
    assert torch.equal(acq.X_evaluation_mask, mask)


@pytest.mark.parametrize("q", [1, 2])
def test_temporal_particle_kg(q):
    history = archive()
    torch.manual_seed(19)
    model = build(history)
    model[0].fit(optimizer_kwargs={"options": {"maxiter": 2}})
    for child in model.entries[1:]:
        child.fit(epochs=2)
    model.eval()
    X = history.X
    target = X.new_tensor([[0.95, 0.2], [0.95, 0.8]])
    mask = torch.ones(q, 4, dtype=torch.bool)

    def utility(samples):
        return (
            samples[0].squeeze(-1)
            * samples[1][..., 1]
            * (1 - samples[2][..., 0])
            * samples[3][..., 2]
        )

    def arrival(candidate):
        return candidate[..., 0, None] + candidate.new_tensor([0.01, 0.02, 0.1, 0.3])

    base = qDecoupledParticleKnowledgeGradient(
        model,
        target,
        utility,
        mask,
        (0.01, None, None, None),
        num_particles=16,
        num_fantasies=4,
        seed=12,
        abstain_utility=0.0,
    )
    acq = TemporalDecoupledParticleKnowledgeGradient(
        base, history, decision_time=0.5, deadline=0.85, arrival=arrival
    )
    assert acq.pending_mask.tolist() == [[False, True, True, False]]
    candidate = X.new_tensor([[0.6, 0.3], [0.6, 0.7]])[:q].unsqueeze(0)
    configured = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "TemporalDecoupledParticleKnowledgeGradient",
            "params": {
                "knowledge_gradient": {"$ref": "base"},
                "history": {"$ref": "history"},
                "decision_time": 0.5,
                "deadline": 0.85,
                "arrival": {"$ref": "arrival"},
            },
        },
        references={"base": base, "history": history, "arrival": arrival},
    )
    assert type(configured) is type(acq)
    with torch.no_grad():
        torch.testing.assert_close(configured(candidate), acq(candidate))
    configured_base = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "qDecoupledParticleKnowledgeGradient",
            "params": {
                "model": {"$ref": "model"},
                "decision_X": target.tolist(),
                "utility": {"$ref": "utility"},
                "X_evaluation_mask": mask.tolist(),
                "observation_noise": [0.01, None, None, None],
                "num_particles": 16,
                "num_fantasies": 4,
                "seed": 12,
                "abstain_utility": 0.0,
            },
        },
        references={"model": model, "utility": utility},
    )
    with torch.no_grad():
        torch.testing.assert_close(configured_base(candidate), base(candidate))
    timely = mask.clone()
    timely[:, 3] = False
    joint = torch.cat((history.X[-1:], candidate[0]), dim=0).unsqueeze(0)
    joint_mask = torch.cat((acq.pending_mask, timely), dim=0)
    with torch.no_grad():
        ordinary = base(candidate)
        torch.testing.assert_close(ordinary, base.incremental_value(candidate, mask))
        expected = base.incremental_value(joint, joint_mask, n_pending=1)
        result = acq(candidate)
        assert result.shape == (1,) and torch.isfinite(result).all()
        torch.testing.assert_close(result, expected)
        zero = base.incremental_value(joint, joint_mask, n_pending=q + 1)
        torch.testing.assert_close(zero, X.new_zeros(1))
        acq.X_evaluation_mask = timely
        torch.testing.assert_close(acq(candidate), result)
        late = candidate.clone()
        late[..., 0] = 0.95
        torch.testing.assert_close(acq(late), X.new_zeros(1))
        changed = history.Y.clone()
        changed[-1, 1:] = 1000
        other = TemporalDecoupledParticleKnowledgeGradient(
            base,
            replace(history, Y=changed),
            decision_time=0.5,
            deadline=0.85,
            arrival=arrival,
        )
        torch.testing.assert_close(other(candidate), result)
    assert torch.equal(base.X_evaluation_mask, mask)
    with pytest.raises(ValueError, match="pending row count"):
        base.incremental_value(joint, joint_mask, n_pending=q + 2)


@pytest.mark.parametrize("method", ["information", "particle_kg"])
@pytest.mark.parametrize("q", [1, 2])
def test_heterogeneous_output_fidelity_search(method, q):
    history = archive()
    X = torch.cat((history.X, history.X.new_ones(4, 1)), dim=-1)
    fidelity = X.new_tensor(
        [[0.5, 1, 0.5, 1], [1, 0.5, 1, 0.5], [0.5, 1, 0.5, 1], [1, 0.5, 1, 0.5]]
    )
    history = replace(history, X=X, fidelity_dim=2, output_fidelities=fidelity)
    torch.manual_seed(19)
    model = make_temporal_heterogeneous_model(
        history,
        decision_time=0.5,
        families=("regression", "binary", "multiclass", "ordinal"),
        num_classes=(None, 2, 3, 3),
        fidelity_dims=(2,),
        max_inducing=3,
    )
    for j, child in enumerate(model.entries):
        train_X, _ = history.training_data(j, 0.5)
        torch.testing.assert_close(child.raw_train_X, train_X)
    model[0].fit(optimizer_kwargs={"options": {"maxiter": 2}})
    for child in model.entries[1:]:
        child.fit(epochs=2)
    model.eval()
    target = X.new_tensor([[0.95, 0.2, 1], [0.95, 0.8, 1]])
    assert torch.isfinite(model[0].posterior(target).mean).all()
    for j, classes in enumerate((2, 3, 3), start=1):
        probs = model[j].probability_posterior(target).mean
        assert probs.shape == (2, classes)
        torch.testing.assert_close(probs.sum(-1), X.new_ones(2))

    def arrival(candidate):
        return candidate[..., 0, None] + candidate.new_tensor([0.01, 0.02, 0.1, 0.3])

    def utility(samples):
        return (
            samples[0].squeeze(-1)
            * samples[1][..., 1]
            * (1 - samples[2][..., 0])
            * samples[3][..., 2]
        )

    mask = torch.ones(q, 4, dtype=torch.bool)
    if method == "information":
        acq = TemporalHeterogeneousInformationGain(
            model,
            history,
            target,
            mask,
            X.new_ones(4),
            (0.01, None, None, None),
            decision_time=0.5,
            deadline=0.85,
            arrival=arrival,
            num_samples=16,
        )
    else:
        base = qDecoupledParticleKnowledgeGradient(
            model,
            target,
            utility,
            mask,
            (0.01, None, None, None),
            num_particles=16,
            num_fantasies=4,
            seed=12,
        )
        acq = TemporalDecoupledParticleKnowledgeGradient(
            base, history, decision_time=0.5, deadline=0.85, arrival=arrival
        )
    torch.testing.assert_close(acq.pending_inputs[:, 2], X.new_tensor([0.5, 1]))
    assert acq.pending_mask.tolist() == [
        [False, True, False, False],
        [False, False, True, False],
    ]

    def scenarios(candidate, paid):
        levels = candidate[..., 2:3]
        preferred = candidate.new_tensor([0.5, 1, 0.5, 1])
        costs = torch.where(
            levels == preferred, candidate.new_tensor(1.0), candidate.new_tensor(5.0)
        )
        return torch.stack((costs, 2 * costs)).masked_fill(~paid, torch.nan)

    budget = CostBudget(8.0 * q + 1.0)
    budget.reserve("existing", 1.0)
    design, paid, levels, score, reservation = optimize_temporal_output_fidelity(
        acq,
        X.new_tensor([[0, 0, 0.5], [1, 1, 1]]),
        mask[:1],
        decision_time=0.5,
        evaluation_time=0.6,
        fidelity_dim=2,
        fidelity_levels=X.new_tensor([0.5, 1]),
        scenario_cost=TemporalScenarioCost(scenarios, confidence=1.0),
        budget=budget,
        q=q,
        num_samples=2,
        seed=17,
    )
    assert design.shape == (q, 3)
    torch.testing.assert_close(design[:, 0], X.new_full((q,), 0.6))
    torch.testing.assert_close(levels, X.new_tensor([[0.5, 1, 0.5, 1]]).expand(q, -1))
    assert torch.equal(paid, mask)
    assert torch.isfinite(score).all()
    torch.testing.assert_close(reservation, X.new_tensor(8.0 * q))
    assert budget.spent == 0 and budget.reserved == 1
    assert torch.equal(acq.X_evaluation_mask, mask)


@pytest.mark.parametrize("invalid", ["target", "context", "category", "time"])
def test_temporal_al_validates_full_schedule_before_callbacks(invalid):
    X = torch.tensor([[0.1, 0.1, 0], [0.2, 0.4, 1]], dtype=torch.double)
    Y = X.new_tensor([[0.1, 0, 0, 0], [0.4, 1, 1, 1]])
    bounds = X.new_tensor([[0, 0, 0], [1, 1, 1]])
    targets = X.new_tensor([0.6, 0.8])
    arrivals = X.new_tensor([0.7, 0.9])
    contexts = X.new_tensor([[0], [1]])
    space = MixedVariableSpace(bounds, categorical_values={2: (0, 1)})
    if invalid == "target":
        targets[-1] = 1.1
        arrivals[-1] = 1.2
    elif invalid == "context":
        contexts[-1] = 1.1
    elif invalid == "category":
        contexts[-1] = 0.5
    else:
        space = MixedVariableSpace(bounds, integer_dims=(0,), categorical_values={2: (0, 1)})

    def unexpected(*args):
        pytest.fail("Invalid schedule must be rejected before any callback")

    with pytest.raises(ValueError):
        run_temporal_al(
            X,
            Y,
            bounds,
            decision_times=X.new_tensor([0.5, 0.7]),
            target_times=targets,
            available_times=arrivals,
            initial_available_times=X[:, 0],
            fit_model=unexpected,
            make_acquisition=unexpected,
            evaluate=unexpected,
            context_indices=(2,),
            contexts=contexts,
            variable_space=space,
            forecast_scenarios=X.new_tensor([[[0], [1]], [[0], [1]]]),
        )


def test_configured_decoupled_active_learning():
    history = archive()
    torch.manual_seed(19)
    model = build(history)
    model[0].fit(optimizer_kwargs={"options": {"maxiter": 2}})
    for child in model.entries[1:]:
        child.fit(epochs=2)
    model.eval()
    target = history.X.new_tensor([[0.95, 0.2], [0.95, 0.8]])
    components = [
        TemporalConditionalInformationGain(model[0], target, observation_variance=0.01),
        *[
            TemporalClassificationInformationGain(child, target, num_samples=16)
            for child in model.entries[1:]
        ],
    ]
    mask = torch.tensor([[True, True, False, False], [False, False, True, True]])
    weights = target.new_ones(4)
    native = qDecoupledActiveLearning(model, components, mask, weights)
    references = {"model": model, "mask": mask}
    references.update({f"child{i}": component for i, component in enumerate(components)})
    configured = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "qDecoupledActiveLearning",
            "params": {
                "model": {"$ref": "model"},
                "components": [{"$ref": f"child{i}"} for i in range(4)],
                "X_evaluation_mask": {"$ref": "mask"},
                "output_weights": weights.tolist(),
            },
        },
        references=references,
    )
    candidate = target.new_tensor([[[0.6, 0.3], [0.6, 0.7]]])
    assert type(configured) is type(native)
    with torch.no_grad():
        native(candidate)
        torch.manual_seed(21)
        expected = native(candidate)
        torch.manual_seed(21)
        torch.testing.assert_close(configured(candidate), expected)
