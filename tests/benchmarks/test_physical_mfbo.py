import math

import pytest

from robotorchan.benchmarks.physical_mfbo import METHODS, run_physical_mfbo


@pytest.mark.parametrize("scenario", ["aligned", "opposite"])
def test_physical_mfbo_budget(scenario):
    rows = run_physical_mfbo(scenario=scenario, seed=3, budget=7, grid_size=5, fantasies=4)
    assert tuple(row["method"] for row in rows) == METHODS
    for row in rows:
        assert row["initial_indices"] == rows[0]["initial_indices"]
        assert row["trace"]
        spent = 0
        indices = set(row["initial_indices"])
        for event in row["trace"]:
            index = event["index"]
            assert index not in indices
            indices.add(index)
            assert event["cost"] == (5 if index % 2 else 2)
            spent += event["cost"]
            assert event["spent"] == spent
        assert spent == row["spent"] <= row["budget"]
        assert all(
            (5 if index % 2 else 2) > row["budget"] - spent
            for index in range(10)
            if index not in indices
        )
        assert row["target_recommendation"][1] == 1.0
        assert row["recommendation_regret"] >= 0
        assert math.isfinite(row["seconds"])
