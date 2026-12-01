import json

import pytest
import torch

from robotorchan.benchmarks.temporal_classification import (
    KINDS,
    METHODS,
    SCENARIOS,
    classification_benchmark_data,
    classification_benchmark_summary,
    run_classification_benchmark,
)


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("kind", KINDS)
def test_classification_benchmark_data(scenario, kind):
    t, y, a = classification_benchmark_data(scenario=scenario, kind=kind, seed=3, n=20)
    tt, yy, aa = classification_benchmark_data(scenario=scenario, kind=kind, seed=3, n=20)
    torch.testing.assert_close(t, tt)
    torch.testing.assert_close(y, yy)
    torch.testing.assert_close(a, aa)
    assert (t.diff() > 0).all()
    assert (a >= t).all()
    assert ((y >= 0) & (y < (2 if kind == "binary" else 3))).all()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
def test_classification_benchmark_smoke(method, kind):
    result = run_classification_benchmark(
        method=method,
        kind=kind,
        scenario="delayed",
        n=20,
        initial_size=14,
        horizons=2,
        stride=3,
        num_samples=16,
        fit_steps=2,
    )
    c = 2 if kind == "binary" else 3
    assert result.probabilities.shape == (2, 2, c)
    torch.testing.assert_close(result.probabilities.sum(-1), result.probabilities.new_ones(2, 2))
    assert result.metrics.count.tolist() == [2, 2]
    assert torch.isfinite(result.metrics.nll).all()
    summary = classification_benchmark_summary(result, method)
    json.dumps(summary, allow_nan=False)
    assert (summary["ranked_probability_score"] is not None) == (kind == "ordinal")
