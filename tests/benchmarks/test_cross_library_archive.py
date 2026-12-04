"""Verify the published cross-library archive without rerunning experiments."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "benchmarks" / "cross_library"


def test_published_artifacts_preserved() -> None:
    baseline = json.loads(
        (ROOT / "common" / "archive_baseline.json").read_text(encoding="utf-8")
    )
    results = ROOT / "results"
    paths = set()
    for artifact in baseline["artifacts"]:
        relative = artifact["path"]
        assert relative not in paths
        paths.add(relative)
        data = (results / relative).read_bytes()
        assert len(data) == artifact["size"], relative
        header = f"blob {len(data)}\0".encode()
        digest = hashlib.sha1(header + data, usedforsecurity=False).hexdigest()
        assert digest == artifact["git_blob_sha1"], relative
    assert paths


def test_legacy_result_locations_contain_only_navigation() -> None:
    for folder in ROOT.iterdir():
        if folder.is_dir() and (
            folder.name.endswith("-results") or folder.name == "findings-and-validation"
        ):
            assert all(
                path.suffix == ".md" for path in folder.rglob("*") if path.is_file()
            ), folder
