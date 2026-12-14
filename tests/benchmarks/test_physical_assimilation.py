import math

import pytest

from robotorchan.benchmarks.physical_assimilation import METHODS, run_assimilation_benchmark


@pytest.mark.parametrize("method", METHODS)
def test_assimilation_benchmark_smoke(method):
    result = run_assimilation_benchmark(method=method, seed=7, n=6, ensemble_size=32)
    assert math.isfinite(result["rmse"])
    assert result["mae"] <= result["rmse"] + 1e-12
    assert result["seconds"] >= 0
    if method == "weak_4dvar":
        assert result["evaluation"] == "window"
        assert result["gaussian_nlpd"] is None
    else:
        assert result["evaluation"] == "causal_analysis"
        assert math.isfinite(result["gaussian_nlpd"])
        assert 0 <= result["coverage_95"] <= 1


def test_linear_gaussian_assimilation_agreement():
    kwargs = dict(scenario="linear", seed=3, n=8)
    reference = run_assimilation_benchmark(method="ekf", **kwargs)
    for method in ("cubature", "ukf"):
        result = run_assimilation_benchmark(method=method, **kwargs)
        assert result["rmse"] == pytest.approx(reference["rmse"], abs=1e-9)
        assert result["gaussian_nlpd"] == pytest.approx(reference["gaussian_nlpd"], abs=1e-9)
