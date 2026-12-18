"""Check the material notebook catalogs against the published evaluation IDs."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from examples.notebooks.case_studies._shared.material_data import load_material_case  # noqa: E402
from examples.notebooks.case_studies._shared.replay import FiniteReplay  # noqa: E402

BENCH = ROOT / "benchmarks/cross_library"


@pytest.mark.parametrize(
    ("case", "group", "shape", "width"),
    [
        ("supercon", "materials", (182, 4), 1),
        ("titanium", "materials", (35, 2), 2),
        ("descriptors", "learning", (512, 81), 1),
    ],
)
def test_snapshot_matches_published_trials(case, group, shape, width):
    inputs, outcomes, source_rows, provenance = load_material_case(BENCH / "data", case)
    assert inputs.shape == shape
    assert not inputs.duplicated().any()
    assert outcomes.shape == (shape[0], width)
    report = BENCH / "results/case_studies" / group
    manifest = json.loads((report / "manifest.json").read_text(encoding="utf-8"))
    with (report / f"{case}.jsonl").open(encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == len(manifest["seeds"]) * len(manifest["methods"][case])

    if case == "descriptors":
        assert provenance["source_sha256"] == manifest["sources"][case][2]
        best = outcomes["critical_temp"].max()
        assert best == 128.5
        for row in rows:
            seen = []
            for stage in row["stages"]:
                seen.extend(stage["new_ids"])
                assert len(seen) == len(set(seen)) == stage["evaluations"]
                assert best - outcomes.loc[seen, "critical_temp"].max() == pytest.approx(
                    stage["metrics"]["gap_kelvin"], abs=1e-10
                )
    else:
        spec = manifest["cases"][case]
        assert spec["sha256"] == provenance["source_sha256"]
        assert spec["source_count"] == provenance["source_rows"]
        for row in rows:
            for point in row["history"]:
                i = point["id"]
                assert outcomes.loc[i].tolist() == point["outcomes"]
                assert list(map(int, source_rows.loc[i].split(";"))) == point["source_rows"]


def test_two_outcomes_are_revealed_and_recorded_together():
    outcomes = {1: (850.0, 9.0), 2: (900.0, float("nan"))}
    replay = FiniteReplay(
        torch.ones(3, 2, dtype=torch.double),
        outcomes.__getitem__,
        budget=2,
        outcome_columns=("strength", "roughness"),
    )
    assert replay.training_data[1].shape == (0, 2)
    assert replay.observe(1) == (850.0, 9.0)
    with pytest.raises(ValueError, match="finite"):
        replay.observe(2)
    assert replay.training_data[1].tolist() == [[850.0, 9.0]]
    assert replay.remaining_ids.tolist() == [0, 2]
    assert replay.history().iloc[0].to_dict() == {
        "candidate_id": 1,
        "evaluations": 1,
        "strength": 850.0,
        "roughness": 9.0,
    }


def test_jarvis_paired_catalog_has_complete_nontrivial_targets():
    inputs, outcomes, _, spec = load_material_case(BENCH / "data", "jarvis_band_gap_fidelity")
    assert inputs["material_id"].is_unique
    assert len(inputs) == 384 and spec["paired_source_rows"] == 18165
    assert outcomes.columns.tolist() == ["opt_gap_eV", "mbj_gap_eV"]
    assert set(inputs.columns).isdisjoint(outcomes.columns)
    assert outcomes["mbj_gap_eV"].between(1.2, 2.2).sum() == 34
    assert outcomes["mbj_gap_eV"].eq(0).any()
    assert (outcomes["opt_gap_eV"] != outcomes["mbj_gap_eV"]).any()


def test_wbm_geometry_catalog_matches_original_crystals():
    candidates, _, _, source = load_material_case(BENCH / "data", "wbm_oxide_screening")
    geometry, outcomes, _, spec = load_material_case(BENCH / "data", "wbm_initial_geometry")
    assert geometry["material_id"].tolist() == candidates["material_id"].tolist()
    assert geometry["material_id"].is_unique and len(geometry) == 389
    assert spec["candidate_csv_sha256"] == source["csv_sha256"]
    assert outcomes.empty
    assert geometry.filter(regex="^initial_").shape == (389, 5)
