import math
from itertools import pairwise

import pytest

from robotorchan.benchmarks.continuous_colabo import METHODS, run_continuous_colabo


@pytest.mark.parametrize("scenario", ["aligned", "opposite"])
def test_continuous_colabo_budget(scenario):
    rows = run_continuous_colabo(scenario=scenario, seed=5, rounds=2, num_samples=4)
    assert tuple(row["method"] for row in rows) == METHODS
    for row in rows:
        assert row["initial_points"] == rows[0]["initial_points"]
        assert len(row["selected_points"]) == 2
        assert all(0 <= point[0] <= 1 for point in row["selected_points"])
        assert all(a >= b >= 0 for a, b in pairwise(row["regret_curve"]))
        assert row["simple_regret"] == row["regret_curve"][-1]
        expected = sum((point[0] - 0.75) ** 2 for point in row["selected_points"])
        assert row["cumulative_regret"] == pytest.approx(expected)
        assert math.isfinite(row["seconds"])
    assert rows[0]["mean_ess"] is None
    assert rows[1]["mean_ess"] == pytest.approx(4)
    assert 1 - 1e-8 <= rows[2]["mean_ess"] <= 4 + 1e-8
