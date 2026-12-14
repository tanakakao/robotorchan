import math
from itertools import pairwise

import pytest

from robotorchan.benchmarks.physical_bo import METHODS, run_physical_bo_benchmark


@pytest.mark.parametrize("scenario", ["aligned", "biased", "opposite"])
def test_physical_bo_paired_budget(scenario):
    kwargs = dict(scenario=scenario, seed=5, rounds=2, num_candidates=11, num_samples=16)
    rows = run_physical_bo_benchmark(**kwargs)
    assert tuple(row["method"] for row in rows) == METHODS
    for row in rows:
        assert row["initial_indices"] == rows[0]["initial_indices"]
        assert len(set(row["initial_indices"] + row["selected_indices"])) == 5
        curve = row["regret_curve"]
        assert len(curve) == 3
        assert all(a >= b >= 0 for a, b in pairwise(curve))
        assert row["simple_regret"] == curve[-1]
        assert row["cumulative_regret"] >= row["simple_regret"]
        assert math.isfinite(row["seconds"])
        if row["method"] == "colabo":
            assert 1 - 1e-8 <= row["mean_ess"] <= 16 + 1e-8
        else:
            assert row["mean_ess"] is None
    repeated = run_physical_bo_benchmark(**kwargs)
    for first, second in zip(rows, repeated, strict=True):
        assert first["selected_indices"] == second["selected_indices"]
        assert first["regret_curve"] == second["regret_curve"]
