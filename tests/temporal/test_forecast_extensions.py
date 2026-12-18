import math

import pytest
import torch
from botorch.models.model import ModelList

from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.temporal.forecast import ForecastResult
from robotorchan.temporal.forecasting.metrics import evaluate_forecast
from robotorchan.temporal.forecasting.recursive import recursive_forecast


def test_multivariate_recursive_model_list():
    torch.manual_seed(12)
    x = torch.rand(10, 2, dtype=torch.double)
    y = x.sin()
    model = ModelList(*(SingleTaskGP(x, y[:, i : i + 1]).eval() for i in range(2))).eval()
    result = recursive_forecast(model, y[:4], steps=3, response_lags=[0], num_samples=64)
    assert result.samples.shape == (64, 3, 2)
    assert torch.isfinite(result.samples).all()
    plug = recursive_forecast(model, y[:4], steps=3, response_lags=[0])
    expected = model.posterior(y[3:4], observation_noise=True).mean
    torch.testing.assert_close(plug.mean[:1], expected)


def test_elapsed_recursive_mixed_features():
    torch.manual_seed(12)
    x = torch.rand(12, 3, dtype=torch.double)
    x[:, 2] = (torch.arange(12) % 2).to(x)
    y = x[:, :1].sin() + 0.2 * x[:, 2:]
    model = MixedSingleTaskGP(x, y, cat_dims=[2]).eval()
    times = x.new_tensor([0.0, 0.1, 0.35, 0.5])
    targets = x.new_tensor([0.7, 1.0, 1.4])
    future = x.new_tensor([[0.0], [1.0], [0.0]])
    result = recursive_forecast(
        model,
        y[:4],
        steps=3,
        response_lags=[0.0, 0.3],
        future_features=future,
        history_times=times,
        target_times=targets,
        num_samples=16,
    )
    initial_x = torch.cat((y[3], y[1], future[0])).unsqueeze(0)
    plug = recursive_forecast(
        model,
        y[:4],
        steps=3,
        response_lags=[0.0, 0.3],
        future_features=future,
        history_times=times,
        target_times=targets,
    )
    expected = model.posterior(initial_x, observation_noise=True).mean
    torch.testing.assert_close(plug.mean[:1], expected)
    assert result.samples.shape == (16, 3, 1)
    with pytest.raises(ValueError, match="max_age"):
        recursive_forecast(
            model,
            y[:4],
            steps=3,
            response_lags=[0.0, 0.3],
            future_features=future,
            history_times=times,
            target_times=targets,
            max_age=0.01,
        )


def test_forecast_scores_gaussian_and_missing():
    y = torch.tensor([[[0.0], [float("nan")]], [[2.0], [float("nan")]]], dtype=torch.double)
    mean = torch.ones_like(y)
    var = torch.ones_like(y)
    scores = evaluate_forecast(ForecastResult(mean, var), y)
    assert scores.count.tolist() == [[2], [0]]
    torch.testing.assert_close(scores.rmse[0], mean.new_tensor([1.0]))
    expected = mean.new_tensor([0.5 * (math.log(2 * math.pi) + 1)])
    torch.testing.assert_close(scores.gaussian_nlpd[0], expected)
    assert torch.isnan(scores.crps[1]).all()
    assert scores.coverage[0].item() == 1


def test_empirical_crps_and_joint_energy_score():
    samples = torch.tensor([[[[0.0], [0.0]]], [[[2.0], [2.0]]]], dtype=torch.double)
    y = torch.ones_like(samples[0])
    result = ForecastResult(samples.mean(0), samples.var(0, unbiased=False), samples)
    scores = evaluate_forecast(result, y)
    torch.testing.assert_close(scores.crps, y.new_full((2, 1), 0.5))
    torch.testing.assert_close(scores.energy_score, y.new_tensor([math.sqrt(2) / 2]))
