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


@pytest.mark.parametrize("method", ("random", "sobol"))
def test_dynamic_baseline_reproducible_trajectory(method):
    options = {"scenario": "jump", "rounds": 6, "seed": 11, "methods": (method,)}
    row = run_dynamic_benchmark(**options)[0]
    repeated = run_dynamic_benchmark(**options, delay=0.2, noise=0.1)[0]
    assert row["selected_x"] == repeated["selected_x"]
    assert len(row["selected_x"]) == len(row["decision_times"]) == 6
    assert all(0 <= x <= 1 for x in row["selected_x"])
    expected = [
        (x - (0.2 if t < 0.55 else 0.8)) ** 2
        for t, x in zip(row["decision_times"], row["selected_x"], strict=True)
    ]
    assert row["instantaneous_regret"] == pytest.approx(expected)
    assert row["cumulative_regret_curve"] == pytest.approx(
        [sum(expected[:i]) for i in range(1, 7)]
    )
    assert row["cumulative_regret"] == pytest.approx(sum(expected))
    assert row["mean_dynamic_regret"] == pytest.approx(sum(expected) / 6)
    assert row["elapsed_seconds"] >= 0
