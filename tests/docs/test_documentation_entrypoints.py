"""Exercise the user-facing GP, BO and search strategy examples in CI."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
QUICKSTART = ROOT / "docs/getting_started/quickstart.md"


def _python_block(path: Path, heading: str) -> str:
    """Select one Python block in a named level-two Markdown section."""
    text = path.read_text(encoding="utf-8")
    section = text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    (code,) = re.findall(r"```python\n(.*?)\n```", section, flags=re.DOTALL)
    return code


def _execute_sections(path: Path, headings: tuple[str, ...]) -> dict[str, object]:
    namespace: dict[str, object] = {}
    default_dtype = torch.get_default_dtype()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            for heading in headings:
                code = _python_block(path, heading)
                exec(compile(code, f"{path.name}: {heading}", "exec"), namespace)
    finally:
        torch.set_default_dtype(default_dtype)
    return namespace


def test_readme_gp_factory_and_search_strategy() -> None:
    result = _execute_sections(
        README,
        ("Quick Start", "統一FactoryとCapability-aware workflow", "高次元の探索戦略"),
    )
    assert result["posterior"].mean.shape == (5, 1)
    assert result["candidates"].shape == (2, 2)
    assert result["candidate"].shape == (1, 2)
    assert torch.isfinite(result["candidate"]).all()


def test_quickstart_gp_and_candidate_optimization() -> None:
    result = _execute_sections(
        QUICKSTART,
        ("Exact GP の最小例", "次の実験条件を提案する\uff08単目的 BO\uff09"),
    )
    assert result["posterior"].mean.shape == (5, 1)
    assert result["candidates"].shape == (2, 2)
    assert torch.isfinite(result["candidates"]).all()
    assert torch.isfinite(result["score"]).all()


def test_numbered_notebook_manifest_has_index_links() -> None:
    manifest_path = ROOT / "examples/run_notebooks.py"
    manifest = ast.parse(manifest_path.read_text(encoding="utf-8"))
    groups = {"DEFAULT_NOTEBOOKS", "SLOW_NOTEBOOKS", "EXCLUDED_NOTEBOOKS"}
    names = {
        name
        for node in manifest.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in groups for target in node.targets)
        for name in ast.literal_eval(node.value)
        if re.match(r"\d+_.*\.ipynb$", name)
    }
    assert names
    index = (ROOT / "examples/README.md").read_text(encoding="utf-8")
    indexed = set(re.findall(r"\]\(notebooks/(\d+_[^/)]+\.ipynb)\)", index))
    assert names == indexed
