import pytest

from robotorchan.benchmarks.dynamic_bo import (
    run_dynamic_benchmark,
    summarize_dynamic_benchmark,
)


def test_dynamic_benchmark_paired_smoke():
    options = {
        "scenario": "jump",
        "rounds": 2,
        "delay": 0.2,
        "noise": 0.03,
        "num_candidates": 8,
        "fit_steps": 2,
        "methods": ("static", "full", "ts"),
    }
    rows = [row for seed in (0, 1) for row in run_dynamic_benchmark(seed=seed, **options)]
    assert len(rows) == 6
    assert all(row["cumulative_regret"] >= 0 for row in rows)
    assert all(0 <= row["tracking_error"] <= 1 for row in rows)
    summary = summarize_dynamic_benchmark(rows)
    assert len(summary) == 3
    assert all(row["n"] == 2 for row in summary)
    assert all(row["cumulative_regret_sd"] >= 0 for row in summary)
    with pytest.raises(ValueError, match="Duplicate seed"):
        summarize_dynamic_benchmark(rows + rows[:1])
