import math

import pytest

from robotorchan.benchmarks.physical_domain_adaptation import (
    METHODS,
    SCENARIOS,
    run_domain_adaptation_benchmark,
)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_domain_adaptation_benchmark(method, scenario):
    result = run_domain_adaptation_benchmark(
        method=method, scenario=scenario, seed=3, n_source=4, n_target=3
    )
    assert math.isfinite(result["rmse"])
    assert result["mae"] <= result["rmse"] + 1e-12
    assert result["early_rmse"] == pytest.approx(result["rmse"])
    if method == "physical":
        assert result["latent_gaussian_nlpd"] is None
        assert result["latent_coverage_95"] is None
    else:
        assert math.isfinite(result["latent_gaussian_nlpd"])
        assert 0 <= result["latent_coverage_95"] <= 1


def test_target_only_benchmark_reproducibility():
    kwargs = dict(method="target_only", seed=7, n_source=4, n_target=3)
    first = run_domain_adaptation_benchmark(**kwargs)
    second = run_domain_adaptation_benchmark(**kwargs)
    assert first["rmse"] == pytest.approx(second["rmse"], abs=1e-12)
    assert first["latent_gaussian_nlpd"] == pytest.approx(second["latent_gaussian_nlpd"])
