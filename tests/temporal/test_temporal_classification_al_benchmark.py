import math

import pytest

from robotorchan.benchmarks.temporal_classification_al import (
    run_temporal_classification_al_benchmark,
)


@pytest.mark.parametrize("family", ["binary", "multiclass", "ordinal"])
def test_temporal_classification_al_benchmark(family):
    rows = run_temporal_classification_al_benchmark(
        family=family,
        rounds=2,
        q=2,
        delay=0.5,
        epochs=2,
        num_samples=8,
        num_candidates=4,
        methods=("random", "epig", "pending"),
    )
    assert [row["method"] for row in rows] == ["random", "epig", "pending"]
    for row in rows:
        assert row["observations"] == 4
        assert 0 <= row["accuracy"] <= 1
        assert 0 <= row["brier"] <= 2 + 1e-8
        assert math.isfinite(row["nll"])
        if family == "ordinal":
            assert 0 <= row["ordinal_mae"] <= 2
            assert 0 <= row["ranked_probability_score"] <= 2 + 1e-8
        else:
            assert row["ordinal_mae"] is None
            assert row["ranked_probability_score"] is None
