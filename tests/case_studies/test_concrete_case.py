"""Verify catalog provenance and the finite-replay observation boundary."""

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.cross_library.case_studies.real_data_comparison import (  # noqa: E402

    SOURCES,

    build_pool,

    read_source,

)
from examples.notebooks.case_studies._shared.replay import (  # noqa: E402
    FiniteReplay,
    best_candidate,
)

BENCHMARK = ROOT / "benchmarks/cross_library"


def test_snapshot_matches_published_catalog(tmp_path):
    snapshot = BENCHMARK / "data/concrete.csv.gz"
    table = read_source("concrete", tmp_path, snapshot=snapshot)
    cached = tmp_path / "concrete.csv"
    assert hashlib.sha256(cached.read_bytes()).hexdigest() == SOURCES["concrete"][1]
    assert read_source("concrete", tmp_path).equals(table)
    pool = build_pool("concrete", table)
    assert (len(table), len(pool.x), int(table["Age"].eq(28).sum())) == (1030, 416, 425)
    assert pool.x.shape == (416, 7)
    manifest = json.loads((BENCHMARK / "results/case_studies/manifest.json").read_text())
    assert pool.y.max().item() == manifest["cases"]["concrete"]["pool_best"]
    with (BENCHMARK / "results/case_studies/concrete.jsonl").open() as stream:
        for line in stream:
            for point in json.loads(line)["history"]:
                index = point["id"]
                assert pool.y[index, 0].item() == point["objective"]
                assert pool.source_rows[index] == tuple(point["source_rows"])

    cached.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        read_source("concrete", tmp_path, snapshot=snapshot)


def test_replay_only_reveals_selected_rows_and_enforces_budget():
    queried = []

    def measure(candidate_id):
        queried.append(candidate_id)
        return float(candidate_id + 10)

    replay = FiniteReplay(torch.arange(4, dtype=torch.double).reshape(4, 1), measure, 2)
    assert replay.training_data[1].shape == (0, 1)
    assert replay.observe(1) == 11
    ids = replay.remaining_ids
    assert ids.tolist() == [0, 2, 3]
    assert best_candidate(ids, torch.tensor([0.0, 0.5, 0.2])) == 2
    with pytest.raises(ValueError, match="finite"):
        best_candidate(ids, torch.tensor([0.0, torch.nan, 0.2]))
    with pytest.raises(ValueError, match="already"):
        replay.observe(1)
    with pytest.raises(ValueError, match="outside"):
        replay.observe(-1)
    assert replay.observe(2) == 12
    with pytest.raises(ValueError, match="budget"):
        replay.observe(3)
    assert queried == [1, 2]
    inputs, values = replay.training_data
    assert inputs.tolist() == [[1], [2]]
    assert values.tolist() == [[11], [12]]
