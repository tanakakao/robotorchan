import math

import pytest

from robotorchan.benchmarks.physical_dynamic_bo import METHODS, run_physical_dynamic_bo


@pytest.mark.parametrize("scenario", ["aligned", "biased", "opposite"])
@pytest.mark.parametrize("delay", [0.0, 0.3])
def test_physical_dynamic_bo_paired_history(scenario, delay):
    rows = run_physical_dynamic_bo(
        scenario=scenario, seed=3, rounds=4, num_candidates=9, delay=delay
    )
    assert tuple(row["method"] for row in rows) == METHODS
    for row in rows:
        times = row["decision_times"]
        assert row["initial_points"] == rows[0]["initial_points"]
        assert times == rows[0]["decision_times"]
        assert len(row["selected_points"]) == len(times) == 4
        assert row["available_counts"] == [
            3 + sum(t + delay <= clock for t in times[:i]) for i, clock in enumerate(times)
        ]
        for point, clock in zip(row["selected_points"], times, strict=True):
            assert point[0] == clock
            assert 0 <= point[1] <= 1
        regrets = row["instantaneous_regret"]
        assert len(regrets) == len(times)
        assert all(math.isfinite(value) and value >= 0 for value in regrets)
        assert row["cumulative_regret"] == sum(regrets)
        assert row["mean_dynamic_regret"] == sum(regrets) / len(times)
        assert row["final_dynamic_regret"] == regrets[-1]
        assert math.isfinite(row["seconds"])
