"""Check engineering objective definitions and candidate order against published trials."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from examples.notebooks.case_studies._shared.engineering import load_engineering_case  # noqa: E402

BENCH = ROOT / "benchmarks/cross_library"


@pytest.mark.parametrize(
    ("case", "report", "shape", "optimum"),
    [
        ("energy", "case-studies-results", (480, 15), 13.79),
        ("airfoil", "case-studies-results/extended", (28, 2), 121.885),
        ("yacht", "case-studies-results/extended", (22, 5), 19.18),
    ],
)
def test_engineering_objectives_and_source_rows(tmp_path, case, report, shape, optimum):
    raw, pool = load_engineering_case(BENCH, tmp_path, case)
    assert pool.x.shape == shape
    assert pool.objective_sign == -1
    assert -pool.y[pool.feasible(pool.y), 0].max().item() == optimum
    for i, source_rows in enumerate(pool.source_rows):
        source = raw.iloc[[index - 1 for index in source_rows]]
        if case == "energy":
            assert source["X7"].item() >= 0.25
            assert -pool.y[i, 0].item() == source["Y2"].item()
            assert pool.y[i, 1].item() == source["Y1"].item()
        elif case == "airfoil":
            assert set(source["frequency"]) == {1000, 2000, 4000}
            assert source["free-stream-velocity"].eq(71.3).all()
            assert -pool.y[i, 0].item() == source["scaled-sound-pressure"].max()
        else:
            assert source[5].item() == 0.40
            assert -pool.y[i, 0].item() == source[6].item()

    if case == "energy":
        assert pool.feasible(pool.y).sum().item() == 161
    with (BENCH / report / f"{case}.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            for point in row["history"]:
                i = point["id"]
                assert tuple(point["source_rows"]) == pool.source_rows[i]
                assert point["objective"] == -pool.y[i, 0].item()
                assert point["feasible"] == bool(pool.feasible(pool.y[i]))

    (tmp_path / f"{case}.csv").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        load_engineering_case(BENCH, tmp_path, case)
