"""Regression tests for temporal graph GP and finite discrete optimization."""

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.knowledge_gradient import qKnowledgeGradient

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.temporal.robust import (
    TemporalBinaryRobustAcquisition,
    TemporalCategoricalRobustAcquisition,
    TemporalRobustAcquisition,
)
from robotorchan.models.temporal.combinatorial import (
    TemporalBinaryGraphGP,
    make_temporal_binary_graph_gp,
)
from robotorchan.objectives.risk import Expectation
from robotorchan.optim import create_optimizer
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_active import run_temporal_al
from robotorchan.optim.temporal_combinatorial import (
    discrete_scenario_constraints,
    optimize_temporal_discrete,
    optimize_temporal_hamming,
)


def data():
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 1.0], [0.2, 1.0, 0.0], [0.3, 1.0, 1.0]],
        dtype=torch.double,
    )
    y = x[:, 1:2] + x[:, 2:3] - x[:, :1]
    return x, y


def test_graph_covariance_and_posterior():
    x, y = data()
    model = TemporalBinaryGraphGP(x, y, time_lengthscale=0.3)
    query = x.new_tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 1.0, 0.0]])
    matrix = model.covar_module(query).to_dense()
    correlation = matrix / matrix.diagonal().unsqueeze(-1)
    torch.testing.assert_close(correlation[0, 1], x.new_tensor(-1.0).exp())
    assert 0 < correlation[0, 2] < 1
    assert torch.linalg.eigvalsh(matrix).min() > 0
    model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    posterior = model.posterior(query.unsqueeze(0))
    assert posterior.mean.shape == (1, 3, 1)
    assert torch.isfinite(posterior.variance).all()
    invalid = query.clone()
    invalid[0, 1] = 0.5
    with pytest.raises(ValueError, match="binary"):
        model.posterior(invalid)


def test_graph_history_ignores_unavailable_outcomes():
    x, y = data()
    arrivals = x.new_tensor([0.0, 0.1, 0.8, 0.9])
    changed = y.clone()
    changed[2:] = 1000
    kwargs = {"decision_time": 0.5, "available_times": arrivals}
    first = make_temporal_binary_graph_gp(x, y, **kwargs)
    second = make_temporal_binary_graph_gp(x, changed, **kwargs)
    torch.testing.assert_close(first.raw_train_X, x[:2])
    torch.testing.assert_close(first.raw_train_Y, second.raw_train_Y)
    query = x.new_tensor([[0.6, 1.0, 0.0]])
    torch.testing.assert_close(first.posterior(query).mean, second.posterior(query).mean)
    window = make_temporal_binary_graph_gp(x, y, max_count=1, **kwargs)
    torch.testing.assert_close(window.raw_train_X, x[1:2])


@pytest.mark.parametrize("q", [1, 2])
def test_native_acquisition_on_finite_binary_pool(q):
    x, y = data()
    model = TemporalBinaryGraphGP(x, y).eval()
    designs = x[:, 1:]
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(1, 2))
    acq = make_dynamic_acquisition(model, method="ucb", q=q)
    torch.manual_seed(9)
    candidate, value = optimize_temporal_discrete(
        acq,
        designs,
        bounds,
        decision_time=0.4,
        target_time=0.6,
        variable_space=space,
        evaluated_X=x,
        pending_X=x.new_tensor([[0.6, 0.0, 0.0]]),
        q=q,
    )
    assert candidate.shape == (q, 3)
    assert torch.all(candidate[:, 0] == 0.6)
    assert torch.all(candidate[:, 1:].sum(-1) > 0)
    assert len(torch.unique(candidate, dim=0)) == q
    assert torch.isfinite(value)


def test_ordered_batches_and_context_exclusion():
    x, y = data()
    model = TemporalBinaryGraphGP(x, y)

    class Utility(AcquisitionFunction):
        def forward(self, X):
            return X[..., 1].sum(-1)

    bounds = x.new_tensor([[0, 0, 0], [1, 3, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(1,), categorical_values={2: (0, 1)})
    designs = x.new_tensor([[0], [1], [2], [3], [3]])
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([[0, 1], [1, 1]]), x.new_tensor([-1, 1]), 1.0),)
    )
    kwargs = {
        "decision_time": 0.3,
        "target_time": 0.5,
        "context_indices": (2,),
        "context": x.new_tensor([1]),
        "variable_space": space,
        "pending_X": x.new_tensor([[0.5, 3, 0]]),
        "evaluated_X": x.new_tensor([[0.1, 2, 1]]),
        "constraints": constraints,
        "q": 2,
    }
    candidate, value = optimize_temporal_discrete(Utility(model), designs, bounds, **kwargs)
    configured = create_optimizer("optimize_temporal_discrete", **kwargs)
    actual, score = configured(Utility(model), designs, bounds)
    torch.testing.assert_close(actual, candidate)
    torch.testing.assert_close(score, value)
    torch.testing.assert_close(candidate, x.new_tensor([[0.5, 1, 1], [0.5, 2, 1]]))
    torch.testing.assert_close(value, x.new_tensor(3))
    with pytest.raises(ValueError, match="max_batches"):
        optimize_temporal_discrete(Utility(model), designs, bounds, max_batches=1, **kwargs)
    candidate, _ = optimize_temporal_discrete(
        Utility(model), designs, bounds, exclude_previous_times=True, **kwargs
    )
    torch.testing.assert_close(candidate[:, 1], x.new_tensor([0, 1]))


def test_temporal_hamming_fixed_context_and_constraints():
    x, y = data()
    model = TemporalBinaryGraphGP(x, y)

    class Utility(AcquisitionFunction):
        def forward(self, X):
            assert torch.all(X[..., 0] == 0.6)
            assert torch.all(X[..., 2] == 1)
            return X[..., 1].sum(-1)

    bounds = x.new_tensor([[0, 0, 0], [1, 4, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(1,), categorical_values={2: (0, 1)})
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1, 2]), x.new_tensor([-1, 2]), -1.0),)
    )
    starts = x.new_tensor([[0], [1], [2], [3], [4]])
    kwargs = dict(
        decision_time=0.4,
        target_time=0.6,
        context_indices=(2,),
        context=x.new_tensor([1]),
        pending_X=x.new_tensor([[0.6, 3, 0]]),
        evaluated_X=x.new_tensor([[0.2, 2, 1]]),
        constraints=constraints,
        trust_region_center=x.new_tensor([0]),
        trust_region_radius=1,
    )
    result = optimize_temporal_hamming(Utility(model), starts, space, **kwargs)
    configured = create_optimizer("optimize_temporal_hamming", **kwargs)
    actual = configured(Utility(model), starts, space)
    torch.testing.assert_close(actual.candidates, result.candidates)
    torch.testing.assert_close(actual.acquisition_value, result.acquisition_value)
    assert actual.metadata == result.metadata
    torch.testing.assert_close(result.candidates, x.new_tensor([[0.6, 2, 1]]))
    torch.testing.assert_close(result.acquisition_value, x.new_tensor(2))


@pytest.mark.parametrize("q,search", [(1, "finite"), (2, "finite"), (1, "hamming")])
def test_sequential_discrete_reservations_and_arrival_window(q, search):
    x, y = data()
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(1, 2))
    seen = []

    class Utility(AcquisitionFunction):
        def forward(self, X):
            return (2 * X[..., 1] + X[..., 2]).sum(-1)

    def fit_model(a, b, now):
        return TemporalBinaryGraphGP(a, b)

    def make_acquisition(model, now, target, pending):
        seen.append(pending.clone())
        return Utility(model)

    result = run_temporal_al(
        x,
        y,
        bounds,
        decision_times=x.new_tensor([0.4, 0.45, 0.85]),
        target_times=x.new_tensor([0.6, 0.6, 0.9]),
        available_times=x.new_tensor([0.8, 0.82, 0.95]),
        initial_available_times=x[:, 0],
        fit_model=fit_model,
        make_acquisition=make_acquisition,
        evaluate=lambda z: z[:, 1:2] + z[:, 2:3] - z[:, :1],
        variable_space=space,
        discrete_designs=x[:, 1:] if search == "finite" else None,
        hamming_restarts=x[:, 1:] if search == "hamming" else None,
        window_size=2,
        q=q,
    )
    assert len(torch.unique(result.candidates[:2].reshape(-1, 3), dim=0)) == 2 * q
    torch.testing.assert_close(result.candidates[0, :, 1:], result.candidates[2, :, 1:])
    torch.testing.assert_close(result.training_counts, torch.tensor([2, 2, 2]))
    assert [len(p) for p in seen] == [0, q, 0]
    assert torch.all(result.retained_indices[2] >= len(x))


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("mean_risk", [False, True])
def test_binary_robust_graph_acquisition(q, mean_risk):
    x, y = data()
    model = TemporalBinaryGraphGP(x, y).eval()
    reference = x.clone()
    reference[:, 0] = 0.6
    masks = torch.tensor([[False, False], [True, False], [False, True]])
    base = make_dynamic_acquisition(model, method="ucb", q=q)
    risk = Expectation() if mean_risk else None
    robust = TemporalBinaryRobustAcquisition(base, masks, dimensions=(1, 2), risk=risk)
    candidate = reference[:q].unsqueeze(0)
    expected_values = []
    for mask in masks:
        perturbed = candidate.clone()
        perturbed[..., 1:] = torch.where(mask, 1 - candidate[..., 1:], candidate[..., 1:])
        expected_values.append(base(perturbed))
    expected = torch.stack(expected_values, dim=-1)
    expected = expected.mean(-1) if mean_risk else expected.amin(-1)
    torch.testing.assert_close(robust(candidate), expected)
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    proposed, value = optimize_temporal_discrete(
        robust,
        x[:, 1:],
        bounds,
        decision_time=0.4,
        target_time=0.6,
        q=q,
    )
    assert torch.all(proposed[:, 0] == 0.6)
    assert len(torch.unique(proposed, dim=0)) == q
    assert torch.isfinite(value)
    invalid = candidate.clone()
    invalid[..., 1] = 0.5
    with pytest.raises(ValueError, match="binary"):
        robust(invalid)
    with pytest.raises(ValueError, match="non-time"):
        TemporalBinaryRobustAcquisition(base, masks, dimensions=(0, 1))
    with pytest.raises(ValueError, match="WorstCase"):
        TemporalBinaryRobustAcquisition(
            base, masks, dimensions=(1, 2), risk=Expectation(), log_worst_case=True
        )


@pytest.mark.parametrize("q", [1, 2])
def test_categorical_transition_scenarios_and_constraints(q):
    x, y = data()

    class Utility(AcquisitionFunction):
        def forward(self, X):
            assert torch.all(X[..., 0] == 0.6)
            assert torch.all(X[..., 2] == 1)
            return X[..., 1].sum(-1)

    bounds = x.new_tensor([[0, 0, 0], [1, 5, 1]])
    space = MixedVariableSpace(bounds, categorical_values={1: (0, 2, 3, 5)})
    levels = {1: x.new_tensor([0, 2, 3, 5])}
    transitions = {1: x.new_tensor([[0, 2, 3, 5], [0, 3, 2, 0]])}
    robust = TemporalCategoricalRobustAcquisition(
        Utility(TemporalBinaryGraphGP(x, y)), levels, transitions
    )
    query = x.new_tensor([[0.6, 2, 1], [0.6, 3, 1]])[:q]
    normal, perturbed = robust.scenario_inputs(query)
    torch.testing.assert_close(normal, query)
    torch.testing.assert_close(perturbed[:, 1], x.new_tensor([3, 2])[:q])
    torch.testing.assert_close(perturbed[:, [0, 2]], query[:, [0, 2]])
    expected = torch.minimum(normal[:, 1].sum(), perturbed[:, 1].sum())
    torch.testing.assert_close(robust(query), expected)
    physical = CandidateConstraints(
        inequality_constraints=((torch.tensor([1]), x.new_tensor([1]), 1.0),)
    )
    constraints = discrete_scenario_constraints(
        robust.scenario_inputs, bounds, q=q, constraints=physical, variable_space=space
    )
    candidate, value = optimize_temporal_discrete(
        robust,
        levels[1].unsqueeze(-1),
        bounds,
        decision_time=0.4,
        target_time=0.6,
        context_indices=(2,),
        context=x.new_tensor([1]),
        variable_space=space,
        constraints=constraints,
        q=q,
    )
    assert torch.all((candidate[:, 1] == 2) | (candidate[:, 1] == 3))
    torch.testing.assert_close(value, x.new_tensor(2 if q == 1 else 5))
    if q == 1:
        result = optimize_temporal_hamming(
            robust,
            levels[1].unsqueeze(-1),
            space,
            decision_time=0.4,
            target_time=0.6,
            context_indices=(2,),
            context=x.new_tensor([1]),
            constraints=constraints,
        )
        torch.testing.assert_close(result.acquisition_value, value)
    invalid = query.clone()
    invalid[:, 1] = 1
    with pytest.raises(ValueError, match="unknown category"):
        robust(invalid)
    with pytest.raises(ValueError, match="transition tables"):
        TemporalCategoricalRobustAcquisition(
            robust.acquisition, levels, {1: x.new_tensor([[0, 1, 3, 5]])}
        )


def test_temporal_discrete_and_hamming_reject_one_shot():
    x, y = data()
    model = TemporalBinaryGraphGP(x, y).eval()
    acquisition = qKnowledgeGradient(model, num_fantasies=4)
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(1, 2))
    kwargs = dict(decision_time=0.4, target_time=0.6)
    with pytest.raises(NotImplementedError, match="one-shot"):
        optimize_temporal_discrete(acquisition, x[:, 1:], bounds, **kwargs)
    with pytest.raises(NotImplementedError, match="one-shot"):
        optimize_temporal_hamming(acquisition, x[:, 1:], space, **kwargs)


@pytest.mark.parametrize("search", ["finite", "hamming"])
def test_forecast_reservations_ignore_unobserved_realized_context(search):
    x, y = data()
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(1, 2))
    designs = x.new_tensor([[0], [1]])
    seen = []

    class Utility(AcquisitionFunction):
        def forward(self, X):
            return (X[..., 1] + X[..., 2]).sum(-1)

    def fit_model(a, b, now):
        return TemporalBinaryGraphGP(a, b)

    def make_acquisition(model, now, target, pending):
        seen.append(pending.clone())
        return Utility(model)

    result = run_temporal_al(
        x,
        y,
        bounds,
        decision_times=x.new_tensor([0.4, 0.45, 0.7]),
        target_times=x.new_tensor([0.6, 0.6, 0.9]),
        available_times=x.new_tensor([0.8, 0.85, 0.95]),
        initial_available_times=x[:, 0],
        fit_model=fit_model,
        make_acquisition=make_acquisition,
        evaluate=lambda z: z[:, 1:2] + z[:, 2:3] - z[:, :1],
        variable_space=space,
        context_indices=(2,),
        contexts=x.new_tensor([[1], [0], [1]]),
        forecast_scenarios=x.new_tensor([[[0], [1]]] * 3),
        discrete_designs=designs if search == "finite" else None,
        hamming_restarts=designs if search == "hamming" else None,
    )
    torch.testing.assert_close(result.candidates[:, 0, 1], x.new_tensor([1, 0, 1]))
    assert [len(p) for p in seen] == [0, 0, 2]
    assert result.training_counts.tolist() == [4, 4, 4]
    torch.testing.assert_close(seen[2][:, 2], x.new_tensor([1, 0]))


@pytest.mark.parametrize("kind", ["continuous", "binary", "categorical"])
@pytest.mark.parametrize(
    "value,log_worst_case,valid",
    [
        (2.0, False, True),
        (-float("inf"), True, True),
        (-float("inf"), False, False),
        (float("inf"), True, False),
        (float("nan"), True, False),
        (float("nan"), False, False),
    ],
)
def test_robust_scenario_utility_contract(kind, value, log_worst_case, valid):
    x, y = data()

    class Utility(AcquisitionFunction):
        def forward(self, X):
            return X.new_full(X.shape[:-2], value)

    base = Utility(TemporalBinaryGraphGP(x, y))
    kwargs = {"log_worst_case": log_worst_case}
    if kind == "continuous":
        acq = TemporalRobustAcquisition(
            base, x.new_tensor([[0.0], [0.1]]), dimensions=(1,), **kwargs
        )
    elif kind == "binary":
        acq = TemporalBinaryRobustAcquisition(
            base, torch.tensor([[False], [True]]), dimensions=(1,), **kwargs
        )
    else:
        acq = TemporalCategoricalRobustAcquisition(
            base, {1: x.new_tensor([0, 1])}, {1: x.new_tensor([[0, 1], [1, 0]])}, **kwargs
        )
    query = x[:2].unsqueeze(0)
    if valid:
        torch.testing.assert_close(acq(query), x.new_tensor([value]))
    else:
        with pytest.raises(ValueError, match=r"Expected .*utilit"):
            acq(query)
