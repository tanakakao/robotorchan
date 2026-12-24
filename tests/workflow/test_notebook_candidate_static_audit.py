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
            "from models import ReplicateNoiseSingleTaskGP as GP\nmodel = GP.from_replicates(X, Y)",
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
        json.dumps({"cells": [{"cell_type": "code", "source": "from models import UnusedGP"}]}),
        encoding="utf-8",
    )
    constructors, _, _ = inspect_notebook(path)
    assert "UnusedGP" not in constructors


def test_mixed_pairwise_notebook_example():
    import torch
    from botorch.acquisition.preference import AnalyticExpectedUtilityOfBestOption

    notebook = SCRIPT.parents[1] / "examples/notebooks/24_pairwise_gp.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    cell = next(cell for cell in cells if cell.get("id") == "mixed-pairwise")

    def latent_utility(x):
        return torch.sin(2.0 * torch.pi * x).squeeze(-1) + 0.35 * x.squeeze(-1)

    torch.manual_seed(0)
    namespace = {
        "torch": torch,
        "dtype": torch.double,
        "latent_utility": latent_utility,
        "AnalyticExpectedUtilityOfBestOption": AnalyticExpectedUtilityOfBestOption,
    }
    exec(compile("".join(cell["source"]), str(notebook), "exec"), namespace)
    assert torch.isfinite(namespace["candidate"]).all()
    assert not torch.equal(namespace["candidate"], namespace["incumbent"])
    assert namespace["observed_value"].numel() == 1
