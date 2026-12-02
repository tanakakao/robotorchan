import math

from robotorchan.benchmarks.temporal_level_set import run_temporal_level_set_benchmark


def test_temporal_level_set_benchmark():
    rows = run_temporal_level_set_benchmark(
        rounds=2,
        q=2,
        delay=0.5,
        grid_size=5,
        num_candidates=4,
        fit_steps=1,
    )
    assert [row["method"] for row in rows] == ["random", "uncertainty", "ivr", "level_set"]
    for row in rows:
        assert row["observations"] == 4
        for metric in ("iou", "false_safe_rate", "false_reject_rate", "brier"):
            assert math.isfinite(row[metric])
            assert 0 <= row[metric] <= 1
