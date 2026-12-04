"""Verify the shared measured recipes and constraint evaluation semantics."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from examples.notebooks.case_studies._shared.slump import (  # noqa: E402
    check_source_checksum,
    constrained_trace,
    load_slump,
)

BENCH = ROOT / "benchmarks/cross_library"


def test_slump_snapshot_matches_archived_measurements(tmp_path):
    recipes, pool = load_slump(BENCH, tmp_path)
    assert recipes.shape == (103, 7)
    assert (pool.x.shape, pool.y.shape) == ((103, 7), (103, 2))
    assert pool.constraint.bounds == (10.0, 20.0)
    assert pool.feasible(pool.y).sum().item() == 24
    assert pool.y[pool.feasible(pool.y), 0].max().item() == 43.95
    archive = BENCH / "results" / "case_studies" / "binary_quality_constraint"
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    check_source_checksum(manifest["source_sha256"])
    with (archive / "trials.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            for point in row["history"]:
                y = pool.y[point["id"]]
                assert y[0].item() == point["objective"]
                assert bool(pool.feasible(y)) is point["passed"]

    (tmp_path / "slump.csv").write_bytes(b"corrupted cache")
    with pytest.raises(ValueError, match="checksum"):
        load_slump(BENCH, tmp_path)


def test_trace_uses_only_passing_strength_and_counts_only_adaptive_failures():
    history = pd.DataFrame(
        {
            "evaluations": [1, 2, 3, 4, 5],
            "strength_MPa": [60, 30, 55, 40, 65],
            "passed": [False, False, False, True, False],
        }
    )
    trace = constrained_trace(history, initial=2, optimum=45)
    np.testing.assert_allclose(trace["regret_MPa"], [np.nan, np.nan, np.nan, 5, 5])
    assert trace["found_passing"].tolist() == [False, False, False, True, True]
    np.testing.assert_allclose(trace["violation_rate"], [np.nan, np.nan, 1, 0.5, 2 / 3])
