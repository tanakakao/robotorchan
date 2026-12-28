"""Plot semantics and paired synthetic campaign contracts."""

import json
import runpy
from pathlib import Path

import pytest
import torch

from robotorchan.functional import FunctionalData
from robotorchan.visualization import (
    prepare_functional_curves_data,
    prepare_functional_map_data,
)

ROOT = Path(__file__).resolve().parents[2]


def test_partial_curves_and_maps():
    t = torch.tensor([0.0, 0.2, 1.0])
    y = torch.tensor([[1.0, torch.nan, 2.0], [0.0, 1.0, 1.0]])
    data = FunctionalData(t, y, mask=y.isfinite(), units=("K",), grid_unit="s")
    chart = prepare_functional_curves_data(
        data,
        mean=t,
        variance=t**2,
        samples=t[None],
        target=t,
        tolerance=0.2,
        profiles={"Candidate": t},
    )
    json.dumps(chart.to_dict(), allow_nan=False)
    assert chart.series[0].x == (0.0, 1.0)
    assert chart.series[3].upper[-1] == pytest.approx(2.959964)
    assert "pointwise" in chart.series[3].interval_label
    assert chart.series[-1].lower[0] == pytest.approx(-0.2)
    assert "K" in chart.ylabel and "s" in chart.xlabel
    field = prepare_functional_map_data(data, y.nan_to_num(), settings=t[[0, 2]])
    assert field.points[0].y == (0.0, 0.0, 1.0, 1.0, 1.0)
    assert field.z[1][2] == 1
    with pytest.raises(ValueError, match="variance"):
        prepare_functional_curves_data(data, mean=t, variance=-t)
    with pytest.raises(ValueError, match="target"):
        prepare_functional_curves_data(data, tolerance=0.2)
    with pytest.raises(ValueError, match="nonnegative"):
        prepare_functional_map_data(data, -y)
    with pytest.raises(ValueError, match="channel"):
        prepare_functional_curves_data(FunctionalData(t, torch.ones(1, 3, 2)))


def test_functional_gallery():
    plots = runpy.run_path(str(ROOT / "examples" / "functional_visualization.py"))["prepare"]()
    assert len(plots) == 8
    for plot in plots:
        json.dumps(plot.to_dict(), allow_nan=False)


def test_paired_campaign():
    campaign = runpy.run_path(str(ROOT / "benchmarks" / "functional" / "campaign.py"))
    rows = campaign["run"](1, [17], 2, ["inverse", "firing", "learning", "fidelity", "pareto"])
    assert len(rows) == 15
    for row in rows:
        assert "failure" not in row, row
        assert 0 < row["cost"] <= 2
        if "indices" in row:
            assert row["indices"][:12] == list(range(12))
            assert len(set(row["indices"])) == 14
            assert row["trace"] == sorted(row["trace"], reverse=row["case"] != "pareto")
    replay = campaign["run"](1, [17], 2, ["inverse"])
    assert [r["indices"] for r in replay] == [r["indices"] for r in rows[:3]]
    failed = dict(rows[0], failure="intentional")
    assert campaign["summarize"]([rows[0], failed])[0]["failures"] == 1


def test_campaign_evidence():
    folder = ROOT / "benchmarks" / "functional"
    report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    campaign = runpy.run_path(str(folder / "campaign.py"))
    records = report["records"]
    expected = {
        (case, method, m, seed)
        for case, (_, methods) in campaign["CASES"].items()
        for method in methods.split()
        for m in (33, 65, 129)
        for seed in range(10)
    }
    assert len(records) == len(expected)
    assert {(r["case"], r["method"], r["nodes"], r["seed"]) for r in records} == expected
    assert all("failure" not in r for r in records)
    for row in report["summary"]:
        assert row["success"] == 10 and not row["failures"]
    panels = runpy.run_path(str(folder / "report.py"))["prepare"](report, 33)
    assert len(panels) == 6
    assert len(panels[0].series[0].x) == 21


def test_positive_noise_scaling():
    run = runpy.run_path(str(ROOT / "examples" / "functional_scaling.py"))["run"]
    result = run("variational", 8, 9, 1, 2, 4, 2**24, positive_noise=True)
    assert 0 <= result["rmse"] < float("inf")
