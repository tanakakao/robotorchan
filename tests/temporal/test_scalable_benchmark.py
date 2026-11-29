import math

from robotorchan.temporal.scalable_benchmark import benchmark_temporal_gp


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
        assert row.rmse >= 0
        assert 0 <= row.coverage_95 <= 1
