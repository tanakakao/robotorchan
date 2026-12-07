"""Cross-feature contracts for forecast safety and multiobjective search."""

from types import SimpleNamespace

import pytest
import torch

from robotorchan.acquisition.forecast import make_forecast_logehvi
from robotorchan.acquisition.temporal_robust import TemporalRobustAcquisition
from robotorchan.models.temporal.multiobjective import make_dynamic_model_list
from robotorchan.optim import create_optimizer
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_combinatorial import discrete_scenario_constraints
from robotorchan.optim.temporal_safe import optimize_temporal_safe_acqf
from robotorchan.semantics.constraints import ContinuousConstraint
from robotorchan.semantics.safety_bounds import safety_confidence_bounds


class ScenarioSafetyModel:
    def posterior(self, X):
        mean = (X[..., 1] + 0.2 * X[..., 2]).unsqueeze(-1)
        return SimpleNamespace(mean=mean, variance=torch.full_like(mean, 0.0025))


@pytest.mark.parametrize("q", [1, 2])
def test_forecast_constrained_hypervolume_with_all_scenario_safety(q):
    X = torch.tensor(
        [[0, 0.2, 0], [0.1, 0.8, 1], [0.2, 0.4, 0], [0.3, 0.9, 1]],
        dtype=torch.double,
    )
    Y = torch.stack((X[:, 1], 1 - X[:, 1], X[:, 1] - 0.8), dim=-1)
    model = make_dynamic_model_list(X, Y, decision_time=0.4).eval()
    bounds = X.new_tensor([[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={2: (0, 1)})
    reference = X.new_tensor([[0.6, 0.25, 0], [0.6, 0.4, 0]])
    scenarios = X.new_tensor([[0], [1]])
    acquisition = make_forecast_logehvi(
        model,
        reference,
        X.new_tensor([-1, -1]),
        (2,),
        scenarios,
        target_time=0.6,
        objective_indices=(0, 1),
        constraint_indices=(2,),
        weights=X.new_tensor([1, 0]),
        mc_samples=16,
        seed=17,
    )
    safety_model = ScenarioSafetyModel()
    safety = [ContinuousConstraint(output=0, threshold=0.8)]
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1, 2]), X.new_tensor([1, -0.1]), 0.1),)
    )
    kwargs = dict(
        decision_time=0.4,
        target_time=0.6,
        context_indices=(2,),
        forecast_scenarios=scenarios,
        variable_space=space,
        constraints=constraints,
        q=q,
        raw_samples=128,
        seed=19,
    )
    points, score = optimize_temporal_safe_acqf(
        acquisition, safety_model, bounds, safety, **kwargs
    )
    configured = create_optimizer("optimize_temporal_safe_acqf", **kwargs)
    actual, actual_score = configured(acquisition, safety_model, bounds, safety)
    torch.testing.assert_close(actual, points)
    torch.testing.assert_close(actual_score, score)
    assert points.shape == (q, 3)
    assert torch.all(points[:, 0] == 0.6)
    assert torch.all(points[:, 2] == 0)
    assert torch.all((points[:, 1] >= 0.2) & (points[:, 1] <= 0.5 + 1e-12))
    for scenario in scenarios:
        actual = points.clone()
        actual[:, 2] = scenario
        _, safe = safety_confidence_bounds(safety_model, actual, safety)
        assert safe.all()
    assert torch.isfinite(score)
    with pytest.raises(ValueError, match="Forecast context outside bounds"):
        optimize_temporal_safe_acqf(
            acquisition,
            safety_model,
            bounds,
            safety,
            decision_time=0.4,
            target_time=0.6,
            context_indices=(2,),
            forecast_scenarios=X.new_tensor([[0], [2]]),
            variable_space=space,
        )


@pytest.mark.parametrize("q", [1, 2])
def test_robust_forecast_hypervolume_safe_search(q):
    X = torch.tensor(
        [[0, 0.2, 0], [0.1, 0.8, 1], [0.2, 0.4, 0], [0.3, 0.9, 1]],
        dtype=torch.double,
    )
    Y = torch.stack((X[:, 1], 1 - X[:, 1], X[:, 1] - 0.8), dim=-1)
    model = make_dynamic_model_list(X, Y, decision_time=0.4).eval()
    bounds = X.new_tensor([[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={2: (0, 1)})
    reference = X.new_tensor([[0.6, 0.25, 0], [0.6, 0.4, 0]])
    scenarios = X.new_tensor([[0], [1]])
    base = make_forecast_logehvi(
        model,
        reference,
        X.new_tensor([-1, -1]),
        (2,),
        scenarios,
        target_time=0.6,
        objective_indices=(0, 1),
        constraint_indices=(2,),
        mc_samples=8,
        seed=17,
    )
    robust = TemporalRobustAcquisition(
        base, X.new_tensor([[-0.05], [0.05]]), dimensions=(1,), log_worst_case=True
    )
    safety_model = ScenarioSafetyModel()
    safety = [ContinuousConstraint(output=0, threshold=0.8)]

    def margin(point):
        margins, _ = safety_confidence_bounds(safety_model, point.unsqueeze(0), safety)
        return margins.amin()

    physical = CandidateConstraints(
        inequality_constraints=((torch.tensor([1, 2]), X.new_tensor([1, -0.1]), 0.1),),
        nonlinear_inequality_constraints=((margin, True),),
    )
    constraints = discrete_scenario_constraints(
        robust.scenario_inputs, bounds, q=q, constraints=physical, variable_space=space
    )
    points, score = optimize_temporal_safe_acqf(
        robust,
        safety_model,
        bounds,
        safety,
        decision_time=0.4,
        target_time=0.6,
        context_indices=(2,),
        forecast_scenarios=scenarios,
        variable_space=space,
        constraints=constraints,
        q=q,
        raw_samples=128,
        seed=23,
    )
    assert points.shape == (q, 3)
    assert torch.all((points[:, 1] >= 0.25 - 1e-12) & (points[:, 1] <= 0.45 + 1e-12))
    for perturbed in robust.scenario_inputs(points):
        torch.testing.assert_close(perturbed[:, 0], points[:, 0])
        torch.testing.assert_close(perturbed[:, 2], points[:, 2])
        for scenario in scenarios:
            actual = perturbed.clone()
            actual[:, 2] = scenario
            _, safe = safety_confidence_bounds(safety_model, actual, safety)
            assert safe.all()
            assert torch.all(actual[:, 1] - 0.1 * actual[:, 2] >= 0.1 - 1e-12)
    expected = torch.stack([base(z.unsqueeze(0)) for z in robust.scenario_inputs(points)]).amin(0)
    torch.testing.assert_close(score, expected.reshape(()))
