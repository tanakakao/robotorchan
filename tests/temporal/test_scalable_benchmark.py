import math
import sys

from robotorchan.benchmarks.temporal.scalability import (
    benchmark_block_temporal_gp,
    benchmark_ski_approximation,
    benchmark_structured_matmul,
    benchmark_temporal_gp,
    benchmark_temporal_gp_isolated,
    benchmark_temporal_sensitivity,
)


def test_scalable_benchmark_smoke():
    results = benchmark_temporal_gp(
        n_train=12, n_test=4, num_inducing=4, grid_size=24, local_size=8, steps=2, repeats=2
    )
    assert [row.method for row in results] == ["exact", "ski", "svgp", "local", "state_space"]
    for row in results:
        assert row.n_train == 12
        assert row.n_used == (8 if row.method == "local" else 12)
        assert all(
            math.isfinite(value)
            for value in (
                row.fit_seconds,
                row.cold_seconds,
                row.warm_seconds,
                row.rmse,
                row.nlpd,
                row.coverage_95,
            )
        )
        assert row.posterior_mean_rmse_vs_exact is not None
        assert row.posterior_covariance_error_vs_exact is not None
        assert math.isfinite(row.posterior_mean_rmse_vs_exact)
        assert math.isfinite(row.posterior_covariance_error_vs_exact)
        if row.method == "exact":
            assert row.posterior_mean_rmse_vs_exact == 0
            assert row.posterior_covariance_error_vs_exact == 0
        assert row.rmse >= 0
        assert 0 <= row.coverage_95 <= 1


def test_isolated_peak_rss():
    row = benchmark_temporal_gp_isolated(
        methods=("state_space",), n_train=8, n_test=3, steps=1, repeats=1
    )[0]
    assert row.method == "state_space"
    if sys.platform in ("linux", "darwin", "win32"):
        assert row.peak_rss_bytes is not None
        assert row.peak_rss_bytes > 0
    else:
        assert row.peak_rss_bytes is None


def test_sensitivity_sweep():
    rows = benchmark_temporal_sensitivity(
        inducing_counts=(3, 4),
        grid_sizes=(16,),
        local_sizes=(4,),
        n_train=8,
        n_test=3,
        steps=1,
        repeats=1,
    )
    assert [(row["method"], row["parameter_value"]) for row in rows] == [
        ("svgp", 3),
        ("svgp", 4),
        ("ski", 16),
        ("local", 4),
    ]
    assert all(math.isfinite(row["rmse"]) for row in rows)


def test_ski_approximation_diagnostic():
    rows = benchmark_ski_approximation(n_train=16, n_test=8, grid_sizes=(16, 64))
    assert [row["grid_size"] for row in rows] == [16, 64]
    for row in rows:
        assert all(math.isfinite(value) and value >= 0 for value in row.values())
    assert rows[-1]["kernel_relative_error"] < rows[0]["kernel_relative_error"]
    assert rows[-1]["kernel_relative_error"] < 0.01


def test_structured_matmul_benchmark():
    rows = benchmark_structured_matmul(time_sizes=(8, 16), task_size=3, repeats=2)
    assert len(rows) == 4
    for row in rows:
        assert row["relative_error"] < 1e-10
        assert row["factor_elements"] < row["dense_elements"]
        assert row["structured_seconds"] >= 0
        assert row["dense_seconds"] >= 0


def test_block_temporal_gp_benchmark():
    rows = benchmark_block_temporal_gp(n_train=8, n_test=3, n_tasks=2, steps=2)
    assert [row["method"] for row in rows] == ["independent", "kronecker"]
    for row in rows:
        assert row["n_tasks"] == 2
        assert math.isfinite(row["rmse"])
        assert row["mean_latent_variance"] >= 0
