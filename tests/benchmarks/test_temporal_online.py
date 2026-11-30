import math

import pytest
import torch

from robotorchan.benchmarks.temporal_online import (
    METHODS,
    SCENARIOS,
    online_benchmark_data,
    run_online_benchmark,
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_online_benchmark_scenarios(scenario):
    x, y = online_benchmark_data(scenario=scenario, seed=42, n=20)
    xx, yy = online_benchmark_data(scenario=scenario, seed=42, n=20)
    torch.testing.assert_close(x, xx)
    torch.testing.assert_close(y, yy)
    assert x.shape == y.shape == (20, 1)
    assert (x[1:] > x[:-1]).all()


@pytest.mark.parametrize("method", METHODS)
def test_online_benchmark_smoke(method):
    result = run_online_benchmark(
        method=method,
        scenario="abrupt",
        n=10,
        initial_size=6,
        batch_size=4,
        window_size=4,
        num_inducing=3,
        epochs=2,
    )
    assert result.mean.shape == result.variance.shape == (4, 1)
    assert result.update_seconds.shape == (1,)
    assert torch.isfinite(result.mean).all()
    assert (result.variance > 0).all()
    summary = result.summary()
    assert all(math.isfinite(summary[k]) for k in ("rmse", "nlpd", "coverage_95"))
    assert 0 <= summary["coverage_95"] <= 1
    if method in ("streaming", "elapsed"):
        assert summary["max_retained_rows"] == 0
    if method == "window":
        assert summary["max_retained_rows"] == 4


def test_online_benchmark_first_prediction_before_update():
    settings = dict(n=16, initial_size=6, num_inducing=3, epochs=2, seed=12)
    streaming = run_online_benchmark(method="streaming", batch_size=2, **settings)
    elapsed = run_online_benchmark(method="elapsed", batch_size=5, **settings)
    torch.testing.assert_close(streaming.mean[:2], elapsed.mean[:2])
    torch.testing.assert_close(streaming.variance[:2], elapsed.variance[:2])
