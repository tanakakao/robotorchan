import json

import pytest
import torch

from robotorchan.benchmarks.temporal_forecast import (
    KERNEL_METHODS,
    METHODS,
    SCENARIOS,
    forecast_benchmark_data,
    forecast_benchmark_summary,
    run_forecast_benchmark,
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_forecast_benchmark_data(scenario):
    t, y = forecast_benchmark_data(scenario=scenario, seed=3, n=16)
    tt, yy = forecast_benchmark_data(scenario=scenario, seed=3, n=16)
    torch.testing.assert_close(t, tt)
    torch.testing.assert_close(y, yy)
    assert (t.diff() > 0).all()


@pytest.mark.parametrize("method", METHODS + KERNEL_METHODS)
def test_forecast_benchmark_smoke(method):
    result = run_forecast_benchmark(
        method=method,
        n=14,
        initial_size=10,
        horizons=2,
        stride=2,
        num_samples=16,
        fit_steps=2,
    )
    assert result.forecast.mean.shape == (2, 2, 1)
    assert torch.isfinite(result.forecast.mean).all()
    assert result.metrics.count.tolist() == [[2], [2]]
    assert torch.isfinite(result.metrics.rmse).all()
    summary = forecast_benchmark_summary(result, method)
    json.dumps(summary, allow_nan=False)
    if method == "recursive_mean":
        assert summary["energy_score"] is None
    else:
        assert len(summary["energy_score"]) == 2


def test_abrupt_scenario_has_paired_level_shift():
    t, stationary = forecast_benchmark_data(scenario="stationary", seed=3, n=16)
    tt, abrupt = forecast_benchmark_data(scenario="abrupt", seed=3, n=16)
    torch.testing.assert_close(t, tt)
    expected = 1.5 * (t >= 0.5).to(t.dtype)
    torch.testing.assert_close((abrupt - stationary).squeeze(-1), expected)


def test_linear_trend_matches_history_only_least_squares():
    t, y = forecast_benchmark_data(scenario="abrupt", seed=3, n=16)
    result = run_forecast_benchmark(
        method="linear_trend",
        scenario="abrupt",
        seed=3,
        n=16,
        initial_size=8,
        horizons=2,
        stride=2,
        num_samples=16,
        fit_steps=2,
    )
    for i, origin in enumerate(result.origins.tolist()):
        history_t = t[: origin + 1]
        history_y = y[: origin + 1]
        design = torch.stack((torch.ones_like(history_t), history_t), dim=-1)
        coefficients = torch.linalg.lstsq(design, history_y).solution
        future = t[origin + 1 : origin + 3]
        query = torch.stack((torch.ones_like(future), future), dim=-1)
        torch.testing.assert_close(result.forecast.mean[i], query @ coefficients)
    assert torch.isfinite(result.metrics.gaussian_nlpd).all()
