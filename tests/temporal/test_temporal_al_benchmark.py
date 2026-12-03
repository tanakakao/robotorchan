import math

import pytest

from robotorchan.benchmarks.temporal_al import (
    run_temporal_al_benchmark,
    summarize_temporal_al_benchmark,
)


def test_temporal_al_benchmark():
    rows = run_temporal_al_benchmark(
        scenario="jump",
        rounds=2,
        q=2,
        delay=0.5,
        num_candidates=4,
        fit_steps=1,
        methods=("random", "ivr", "pending"),
    )
    assert [row["method"] for row in rows] == ["random", "ivr", "pending"]
    for row in rows:
        assert row["observations"] == 4
        assert 0 <= row["latent_coverage"] <= 1
        for metric in ("rmse", "latent_nlpd", "mean_variance"):
            assert math.isfinite(row[metric])
        assert row["rmse"] >= 0
        assert row["mean_variance"] >= 0
    summaries = summarize_temporal_al_benchmark(rows)
    assert len(summaries) == 3
    assert summaries[0]["rmse_mean"] == rows[0]["rmse"]
    assert summaries[0]["rmse_sd"] is None
    with pytest.raises(ValueError, match="Duplicate seed"):
        summarize_temporal_al_benchmark(rows + rows)


def test_temporal_al_benchmark_invalid_settings():
    with pytest.raises(ValueError, match="Invalid"):
        run_temporal_al_benchmark(delay=-1)
