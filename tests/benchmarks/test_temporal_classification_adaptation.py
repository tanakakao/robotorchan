import json

import pytest

from robotorchan.benchmarks.temporal_classification import KINDS
from robotorchan.benchmarks.temporal_classification_adaptation import (
    POLICIES,
    run_classification_adaptation_benchmark,
)


@pytest.mark.parametrize("kind", KINDS)
def test_adaptation_benchmark(kind):
    rows = run_classification_adaptation_benchmark(
        kind=kind, scenario="delayed", n=18, initial_size=9, fit_steps=2, window_size=6
    )
    refits, calibration = rows[:4], rows[4:]
    assert [r["method"] for r in refits] == list(POLICIES)
    assert refits[0]["fit_count"] == 1
    assert refits[1]["fit_count"] == refits[2]["fit_count"] >= 2
    assert all(r["count"] == [9] for r in refits)
    assert calibration[0]["origins"] == calibration[1]["origins"]
    assert calibration[0]["count"] == calibration[1]["count"]
    assert len(calibration[1]["temperatures"]) == len(calibration[1]["origins"])
    assert all(r["kind"] == kind for r in rows)
    json.dumps(rows, allow_nan=False)
