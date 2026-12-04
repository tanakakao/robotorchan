"""Run the comparison entry point without optional external packages."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from robotorchan.benchmarks.persistence import trajectory_from_record

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks/cross_library/run.py"


def test_shared_fixture_deterministic_trajectory_and_budget(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            [
                dict(problem="noisy_quadratic", library=name, q=2, initial=4, total=9, mode="A")
                for name in ("random", "sobol")
            ]
        ),
        encoding="utf-8",
    )

    def run(name: str) -> list[dict]:
        target = tmp_path / name
        csv_target = target.with_suffix(".csv")
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--config",
                str(config),
                "--output",
                str(target),
                "--summary",
                str(csv_target),
            ],
            check=True,
            timeout=90,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
        records = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
        with csv_target.open(encoding="utf-8", newline="") as summary:
            assert [row["status"] for row in csv.DictReader(summary)] == ["ok", "ok"]
        return records

    first, second = run("first.jsonl"), run("second.jsonl")
    assert first[0]["initial_data_id"] == first[1]["initial_data_id"]
    assert first[0]["initial_data"] == first[1]["initial_data"]
    candidate_histories = []
    for a, b in zip(first, second, strict=True):
        assert a["status"] == b["status"] == "ok"
        assert a["trajectory"]["tensors"] == b["trajectory"]["tensors"]
        assert a["metrics"] == b["metrics"]
        trajectory = trajectory_from_record(a["trajectory"])
        assert a["evaluation_count"] == 9
        assert trajectory.completed_batches == (2, 4, 5)
        assert trajectory.evaluation_count == 5
        assert len(a["metrics"]["simple_regret"]) == 9
        candidate_histories.append(trajectory.X[4:].tolist())
    assert candidate_histories[0] != candidate_histories[1]


def test_unsupported_case_writes_a_failure_record(tmp_path: Path) -> None:
    config, output = tmp_path / "config.json", tmp_path / "output.jsonl"
    config.write_text(
        json.dumps(
            [
                dict(
                    problem="constrained_annulus",
                    library="baybe",
                    q=1,
                    initial=4,
                    total=5,
                    mode="A",
                )
            ]
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--config", str(config), "--output", str(output)],
        check=False,
        timeout=90,
    )
    row = json.loads(output.read_text(encoding="utf-8"))
    assert result.returncode == 1
    assert row["status"] == "unsupported"
    assert row["error"]
    assert row["evaluation_count"] == 0
    assert row["trajectory"] is None


def test_analysis_pairs_only_matching_seeds_and_checks_fingerprints(monkeypatch) -> None:
    import importlib

    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    analyze = importlib.import_module("analyze")

    def trial(name, seed, value):
        return dict(
            schema_version=1,
            commit="fixed",
            profile="standard",
            environment={"threads": 1},
            config={"problem": "test", "q": 2, "initial_points": 3},
            library=name,
            library_version="1",
            mode="A",
            seed=seed,
            initial_data_id=f"fixture-{seed}",
            evaluation_count=6,
            evaluation_budget_total=6,
            metrics={
                "simple_regret": [4, 4, 4, 3, 2, value],
                "feasible_count": 6,
                "constraint_violation_rate": 0.0,
            },
            status="ok",
            trajectory={"candidate_seconds": [0.1, 0.2]},
        )

    rows = [
        trial("sobol", 100, 3),
        trial("sobol", 101, 2),
        trial("botorch", 100, 1),
        trial("botorch", 101, None),
    ]
    summary, paired, curves = analyze.compare(analyze.group_records(rows), {100, 101, 102})
    assert summary[0]["finite_final_runs"] == 1
    assert summary[0]["missing_runs"] == 1
    assert paired[0]["pairs"] == 1
    assert paired[0]["mean_difference"] == -2
    assert paired[0]["ci_lower"] is None
    assert [row["evaluations"] for row in curves if row["library"] == "botorch"] == [3, 5, 6]
    rows[2]["initial_data_id"] = "different"
    import pytest

    with pytest.raises(ValueError, match="fingerprint"):
        analyze.group_records(rows)


def test_feasibility_summary_separates_initial_points_from_proposals(monkeypatch) -> None:
    import importlib

    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    analyze = importlib.import_module("analyze")
    key = (("constrained", 1, 3, 5), "A", "botorch")
    run = {
        "seed": 100,
        "status": "ok",
        "problem_metadata": {"n_constraints": 2},
        "initial_data": {"constraints": [[-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]},
        "observed_batches": [{"constraints": [[0.0, 0.2]]}, {"constraints": [[0.1, -0.2]]}],
        "evaluation_count": 5,
    }
    [summary] = analyze.summarize_feasibility({key: {100: run, 101: {"status": "timeout"}}})
    assert summary["successful"] == 1
    assert summary["initial_feasible_runs"] == 0
    assert summary["proposal_feasible_runs"] == 1
    assert summary["recovered_runs"] == 1
    assert summary["median_proposal_violation_fraction"] == 0.5


def test_domain_helpers_are_importable_packages() -> None:
    """Legacy helper imports and nested runner imports must share a package."""
    code = """
import importlib.util
from pathlib import Path
import sys

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
for name, runner in (
    ("surrogates", "surrogate_comparison.py"),
    ("acquisition_optimizers", "optimizer_domain_comparison.py"),
):
    spec = importlib.util.find_spec(name)
    assert spec is not None and spec.submodule_search_locations is not None
    assert Path(spec.origin) == root / name / "__init__.py"
    assert (Path(spec.origin).parent / runner).is_file()
"""
    subprocess.run(
        [sys.executable, "-c", code, str(SCRIPT.parent)],
        check=True,
        timeout=30,
    )


def test_reorganized_cli_help_and_legacy_entry_points(tmp_path: Path) -> None:
    """Check representative commands without fitting models or downloading data."""
    root = SCRIPT.parent
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(root), str(root.parent), os.environ.get("PYTHONPATH", "")]
        ),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    for relative in ("case_studies/case_study_inventory.py",):
        canonical = root / relative
        legacy = root / canonical.name
        for script in (canonical, legacy):
            result = subprocess.run(
                [sys.executable, str(script), "--help"],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            assert result.returncode == 0, f"{script}: {result.stderr}"
            assert "usage:" in result.stdout.lower(), str(script)
    assert not list(tmp_path.iterdir())


def test_legacy_cli_without_pythonpath(tmp_path: Path) -> None:
    """Documented legacy entry points must work without a custom import path."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    for name in (
        "run.py",
        "case_study_inventory.py",
    ):
        result = subprocess.run(
            [sys.executable, str(SCRIPT.parent / name), "--help"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, f"{name}: {result.stderr}"
        assert "usage:" in result.stdout.lower(), name


def test_archived_case_inventory_reproduces_published_csv(tmp_path: Path) -> None:
    """Reconcile archived manifests, trials and summaries without new evaluations."""
    root = SCRIPT.parent
    archived = root / "results" / "case_studies" / "case-inventory.csv"
    result = subprocess.run(
        [sys.executable, str(root / "case_study_inventory.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    expected = list(csv.DictReader(archived.read_text(encoding="utf-8").splitlines()))
    actual = list(csv.DictReader(result.stdout.splitlines()))
    assert expected
    assert actual == expected
    assert not list(tmp_path.iterdir())


def test_canonical_domain_cli(tmp_path: Path) -> None:
    root = SCRIPT.parent
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)
    for module in (
        "surrogates.surrogate_comparison",
        "surrogates.probabilistic_surrogate_comparison",
        "surrogates.surrogate_scaling",
        "surrogates.surrogate_scaling_report",
        "acquisition_optimizers.optimizer_domain_comparison",
        "acquisition_optimizers.optimizer_comparison_report",
        "optimization.run",
        "advanced_bo.turbo_comparison",
        "advanced_bo.safe_bo_comparison",
        "advanced_bo.advanced_bo_comparison",
        "advanced_bo.advanced_bo_comparison_report",
        "advanced_bo.multifidelity_comparison_report",
        "advanced_bo.preference_context_comparison_report",
        "advanced_bo.sequential_bo_comparison_report",
        "advanced_bo.turbo_comparison_report",
        "active_learning.active_learning_comparison",
        "active_learning.active_learning_comparison_report",
        "active_learning.active_learning_multiclass_report",
    ):
        result = subprocess.run(
            [sys.executable, "-m", f"benchmarks.cross_library.{module}", "--help"],
            cwd=root.parents[1],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, f"{module}: {result.stderr}"
        assert "usage:" in result.stdout.lower(), module
    assert not list(tmp_path.iterdir())
