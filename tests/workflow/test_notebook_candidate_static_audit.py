"""Regression tests for notebook model candidate static evidence."""

import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/audit_notebook_model_candidates.py"


@pytest.mark.parametrize(
    "source,expected",
    [
        (
            "from models import ReplicateNoiseSingleTaskGP as GP\n"
            "model = GP.from_replicates(X, Y)",
            {"ReplicateNoiseSingleTaskGP"},
        ),
        (
            "from models import FirstGP, SecondGP\n"
            "cls = FirstGP if mixed else SecondGP\n"
            "model = cls(X, Y)",
            {"FirstGP", "SecondGP"},
        ),
        (
            "from models import FirstGP\ncls = FirstGP\nmodel = cls(X, Y)",
            {"FirstGP"},
        ),
    ],
)
def test_constructor_evidence(tmp_path, source, expected):
    inspect_notebook = runpy.run_path(str(SCRIPT))["inspect_notebook"]
    path = tmp_path / "example.ipynb"
    path.write_text(
        json.dumps({"cells": [{"cell_type": "code", "source": source}]}),
        encoding="utf-8",
    )
    constructors, candidate, evaluation = inspect_notebook(path)
    assert expected <= constructors
    assert not candidate
    assert not evaluation


def test_import_without_call_is_not_constructor_evidence(tmp_path):
    inspect_notebook = runpy.run_path(str(SCRIPT))["inspect_notebook"]
    path = tmp_path / "example.ipynb"
    path.write_text(
        json.dumps(
            {"cells": [{"cell_type": "code", "source": "from models import UnusedGP"}]}
        ),
        encoding="utf-8",
    )
    constructors, _, _ = inspect_notebook(path)
    assert "UnusedGP" not in constructors
