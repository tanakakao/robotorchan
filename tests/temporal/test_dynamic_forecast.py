import pytest
import torch

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.dynamic_lookahead import DynamicKnowledgeGradient
from robotorchan.acquisition.forecast import ForecastAwareAcquisition
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.constraints.evaluation import candidate_is_feasible
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.dynamic_loop import run_dynamic_bo
from robotorchan.optim.forecast_constraints import forecast_candidate_constraints
from robotorchan.optim.trust_region.turbo import TuRBOState


@pytest.fixture
def model_data():
    t = torch.linspace(0, 0.5, 10, dtype=torch.double)
    X = torch.stack((t, (t * 7).sin().abs()), -1)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.5).eval()
    return model, X


@pytest.mark.parametrize("method", ["ucb", "ei"])
def test_forecast_aggregation(model_data, method):
    model, X = model_data
    options = {"best_f": 0.5} if method == "ei" else {}
    base = make_dynamic_acquisition(model, method=method, **options)
    scenarios = X.new_tensor([[0.6], [0.9]])
    acq = ForecastAwareAcquisition(
        base, (0,), scenarios, weights=X.new_tensor([1, 3]), log_utility=method == "ei"
    )
    candidates = X[:4, None, :].clone().requires_grad_()
    first, second = candidates.clone(), candidates.clone()
    first[..., 0], second[..., 0] = 0.6, 0.9
    a, b = base(first), base(second)
    expected = (a.exp() * 0.25 + b.exp() * 0.75).log() if method == "ei" else a * 0.25 + b * 0.75
    actual = acq(candidates)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert torch.isfinite(candidates.grad).all()
    assert (candidates.grad[..., 0] == 0).all()


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("maximize", [False, True])
def test_dynamic_kg(model_data, q, maximize):
    model, X = model_data
    reference = X.clone()
    reference[:, 0] = 0.9
    acq = DynamicKnowledgeGradient(
        model, reference, observation_variance=0.01, num_fantasies=32, maximize=maximize
    )
    candidates = X[:q].clone()
    candidates[:, 0] = 0.6
    candidates.requires_grad_()
    value = acq(candidates)
    assert torch.isfinite(value).all()
    assert (value >= -1e-10).all()
    value.sum().backward()
    assert torch.isfinite(candidates.grad).all()
    proposed, utility = optimize_acqf_at_time(
        acq,
        X.new_tensor([[0, 0], [1, 1]]),
        decision_time=0.5,
        target_time=0.6,
        q=q,
        optimizer="sobol",
        raw_samples=16,
        seed=7,
    )
    assert proposed.shape == (q, 2)
    torch.testing.assert_close(proposed[:, 0], X.new_full((q,), 0.6))
    assert torch.isfinite(utility).all()


@pytest.mark.parametrize("method", ["ucb", "ei", "kg"])
def test_forecast_and_lookahead_loop(model_data, method):
    _, X = model_data
    X = torch.cat((X, X[:, 1:2]), dim=-1)
    times = X.new_tensor([0.6, 0.7])
    bounds = X.new_tensor([[0, 0, 0], [1, 1, 1]])
    options = (
        {
            "lookahead_times": X.new_tensor([0.8, 0.9]),
            "lookahead_contexts": X.new_full((2, 1), 0.8),
            "num_fantasies": 8,
        }
        if method == "kg"
        else {
            "forecast_scenarios": X.new_tensor([[[0.2], [0.8]], [[0.3], [0.9]]]),
            "forecast_weights": X.new_tensor([[1, 2], [2, 1]]),
        }
    )
    result = run_dynamic_bo(
        X,
        X[:, 1:2],
        bounds,
        times,
        times,
        lambda x: x[:, 1:2],
        available_times=X.new_tensor([0.75, 0.8]),
        context_indices=(2,),
        contexts=X.new_full((2, 1), 0.5),
        method=method,
        q=2,
        num_candidates=8,
        fit_steps=2,
        **options,
    )
    assert result.training_counts.tolist() == [len(X), len(X)]
    torch.testing.assert_close(result.candidates[:, :, 0], times[:, None].expand(-1, 2))
    torch.testing.assert_close(result.candidates[:, :, 2], X.new_full((2, 2), 0.5))


def test_kg_rejects_unavailable_observation(model_data):
    _, X = model_data
    times = X.new_tensor([0.6])
    with pytest.raises(ValueError, match="observation arrival"):
        run_dynamic_bo(
            X,
            X[:, 1:2],
            X.new_tensor([[0, 0], [1, 1]]),
            times,
            times,
            lambda x: x[:, 1:2],
            method="kg",
            available_times=X.new_tensor([0.9]),
            lookahead_times=X.new_tensor([0.8]),
        )


def test_forecast_constraints_joint_and_pointwise():
    X = torch.tensor([[[0.6, 0.5], [0.7, 0.5]]], dtype=torch.double)
    constraints = CandidateConstraints(
        inequality_constraints=(
            (torch.tensor([0, 1]), X.new_tensor([1, -1]), 0.0),
            (torch.tensor([[0, 0], [1, 1]]), X.new_tensor([1, -1]), 0.0),
        ),
        nonlinear_inequality_constraints=((lambda x: x[0] - x[1], True),),
    )
    robust = forecast_candidate_constraints(constraints, (1,), X.new_tensor([[0.2], [0.8]]))
    assert not candidate_is_feasible(X, robust).item()
    X[..., 0] = 0.9
    assert candidate_is_feasible(X, robust).item()


@pytest.mark.parametrize("method", ["ucb", "ei", "kg"])
@pytest.mark.parametrize("local", [False, True])
def test_constrained_mixed_forecast_loop(model_data, method, local):
    _, X = model_data
    X = torch.cat((X, X[:, 1:2], (torch.arange(len(X)) % 2).to(X)[:, None]), -1)
    bounds = X.new_tensor([[0, 0, 0, 0], [1, 1, 1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={3: (0.0, 1.0)})
    times = X.new_tensor([0.6])
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1, 2]), X.new_tensor([1, -1]), 0.0),)
    )
    options = (
        {"lookahead_times": X.new_tensor([0.9]), "lookahead_contexts": X.new_tensor([[0.3]])}
        if method == "kg"
        else {"forecast_scenarios": X.new_tensor([[[0.2], [0.4]]])}
    )
    result = run_dynamic_bo(
        X,
        X[:, 1:2],
        bounds,
        times,
        times,
        lambda x: x[:, 1:2],
        method=method,
        context_indices=(2,),
        contexts=X.new_tensor([[0.3]]),
        variable_space=space,
        constraints=constraints,
        trust_region=TuRBOState(dim=1, batch_size=2, length=0.4) if local else None,
        q=2,
        num_candidates=64,
        fit_steps=2,
        **options,
    )
    threshold = 0.3 if method == "kg" else 0.4
    assert (result.candidates[..., 1] >= threshold - 1e-6).all()
    assert (result.candidates[..., 3] == result.candidates[..., 3].round()).all()
    if local:
        assert result.trust_region_centers.shape == (1, 4)
        distance = (result.candidates[0, :, 1] - result.trust_region_centers[0, 1]).abs()
        assert (distance <= 0.2 + 1e-6).all()
