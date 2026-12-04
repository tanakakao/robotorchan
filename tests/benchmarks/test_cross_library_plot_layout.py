"""Regression checks for cross-library plotting entry points."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "benchmarks" / "cross_library"
PLOTS = {
    "surrogate_comparison_plot.py": "surrogates",
    "surrogate_scaling_plot.py": "surrogates",
    "optimizer_comparison_plot.py": "acquisition_optimizers",
}


def test_plot_implementations_without_legacy_entry_points() -> None:
    for filename, directory in PLOTS.items():
        implementation = ROOT / directory / filename
        legacy = ROOT / filename
        assert implementation.is_file()
        assert not legacy.exists()
        implementation_ast = ast.parse(implementation.read_text(encoding="utf-8"))
        assert any(
            isinstance(node, ast.FunctionDef) and node.name == "plot"
            for node in implementation_ast.body
        )
        assert any(isinstance(node, ast.If) for node in implementation_ast.body)
