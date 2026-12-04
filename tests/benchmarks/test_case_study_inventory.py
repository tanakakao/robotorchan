"""Check that the Phase 9 audit preserves distinct metric denominators."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks" / "cross_library"
SCRIPT = BENCHMARKS / "case_studies" / "case_study_inventory.py"
RESULTS = BENCHMARKS / "results" / "case_studies"


def test_published_case_inventory_reproduces() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(RESULTS)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == (RESULTS / "case-inventory.csv").read_text()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("duplicate", "Missing or duplicate summary metric"),
        ("too_many", "Invalid metric sample count"),
        ("negative", "Invalid metric sample count"),
    ],
)
def test_rejects_invalid_metric_summary(tmp_path: Path, change: str, message: str) -> None:
    shutil.copytree(RESULTS, tmp_path, dirs_exist_ok=True)
    summary = tmp_path / "summary.csv"
    with summary.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    assert fields is not None
    if change == "duplicate":
        rows.append(rows[0].copy())
    else:
        rows[0]["values"] = str(int(rows[0]["completed"]) + 1 if change == "too_many" else -1)
    with summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path)], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert message in result.stderr
