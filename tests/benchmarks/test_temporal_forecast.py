import json

import pytest
import torch

from robotorchan.benchmarks.temporal_forecast import (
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


@pytest.mark.parametrize("method", METHODS)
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
