import pytest
import torch

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.forecast import direct_forecast, joint_forecast, scenario_forecast
from robotorchan.temporal.forecasting.recursive import recursive_forecast


def test_joint_and_direct_forecast():
    torch.manual_seed(12)
    x = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    model = SingleTaskGP(x, torch.cat((x.sin(), x.cos()), dim=-1)).eval()
    query = x[-3:].unsqueeze(0)
    joint = joint_forecast(model, query, num_samples=32)
    direct = direct_forecast(model, query, horizons=2, num_samples=32)
    assert direct.mean.shape == (1, 3, 2, 1)
    assert direct.samples.shape == (32, 1, 3, 2, 1)
    torch.testing.assert_close(direct.mean.squeeze(-1), joint.mean)
    torch.testing.assert_close(direct.variance.squeeze(-1), joint.variance)
    assert direct.quantiles(x.new_tensor([0.05, 0.95])).shape == (2, 1, 3, 2, 1)
    with pytest.raises(ValueError, match="Model outputs"):
        direct_forecast(model, query, horizons=3)


def test_scenario_mixture_moments_and_draws():
    torch.manual_seed(12)
    x = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    model = SingleTaskGP(x, 5 * x, outcome_transform=None).eval()
    scenarios = torch.stack((x[:2], x[-2:]))
    weights = x.new_tensor([0.25, 0.75])
    result = scenario_forecast(model, scenarios, weights=weights, num_samples=2048)
    p, q = [model.posterior(s) for s in scenarios]
    expected = 0.25 * p.mean + 0.75 * q.mean
    variance = 0.25 * (p.variance + (p.mean - expected).square()) + 0.75 * (
        q.variance + (q.mean - expected).square()
    )
    torch.testing.assert_close(result.mean, expected)
    torch.testing.assert_close(result.variance, variance)
    torch.testing.assert_close(result.samples.mean(0), expected, atol=0.15, rtol=0)
    assert result.samples.shape == (2048, 2, 1)
    only = scenario_forecast(model, scenarios, weights=x.new_tensor([1.0, 0.0]))
    torch.testing.assert_close(only.mean, p.mean)


def test_recursive_first_step_and_shape():
    torch.manual_seed(12)
    x = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    model = SingleTaskGP(x, x.sin(), outcome_transform=None).eval()
    history = x[-3:]
    plug = recursive_forecast(model, history, steps=3, response_lags=[0])
    sampled = recursive_forecast(model, history, steps=3, response_lags=[0], num_samples=512)
    posterior = model.posterior(history[-1:], observation_noise=True)
    torch.testing.assert_close(plug.mean[:1], posterior.mean)
    torch.testing.assert_close(plug.variance[:1], posterior.variance)
    torch.testing.assert_close(sampled.mean[:1], posterior.mean, atol=0.08, rtol=0)
    assert sampled.samples.shape == (512, 3, 1)
    assert torch.isfinite(sampled.samples).all()
    assert (sampled.variance >= 0).all()


def test_recursive_repeated_input_preserves_latent_dependence():
    torch.manual_seed(12)
    x = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    model = SingleTaskGP(x, x.sin(), outcome_transform=None).eval()
    # Lag 3 reads identical historical inputs for the first three steps.
    history = x.new_full((4, 1), 0.5)
    result = recursive_forecast(
        model, history, steps=3, response_lags=[3], num_samples=128, observation_noise=False
    )
    assert (result.samples[:, 1:] - result.samples[:, :1]).abs().max() < 0.005


def test_recursive_exogenous_features():
    x = torch.rand(10, 2, dtype=torch.double)
    model = SingleTaskGP(x, x.sum(-1, keepdim=True)).eval()
    history = x[:3, :1]
    future = x[:2, 1:]
    result = recursive_forecast(
        model, history, steps=2, response_lags=[0], future_features=future, num_samples=16
    )
    assert result.samples.shape == (16, 2, 1)
    with pytest.raises(ValueError, match="Future features"):
        recursive_forecast(model, history, steps=3, response_lags=[0], future_features=future)
