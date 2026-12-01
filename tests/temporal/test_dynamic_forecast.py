import pytest
import torch

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.dynamic_lookahead import DynamicKnowledgeGradient
from robotorchan.acquisition.forecast import ForecastAwareAcquisition
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.dynamic import optimize_acqf_at_time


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
