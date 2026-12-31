"""Exercise user-facing GP, BO, search, UQ and sensitivity examples in CI."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
QUICKSTART = ROOT / "docs/getting_started/quickstart.md"
UQ_SENSITIVITY = ROOT / "docs/getting_started/uq_sensitivity.md"


def _python_block(path: Path, heading: str) -> str:
    """Select one Python block in a named level-two Markdown section."""
    text = path.read_text(encoding="utf-8")
    section = text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    (code,) = re.findall(r"```python\n(.*?)\n```", section, flags=re.DOTALL)
    return code


def _execute_sections(
    path: Path, headings: tuple[str, ...], namespace: dict[str, object] | None = None
) -> dict[str, object]:
    namespace = {} if namespace is None else namespace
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


def test_uq_and_sensitivity_documented_examples() -> None:
    uq = _execute_sections(
        UQ_SENSITIVITY,
        (
            "最小例\uff1a入力分布から応答の平均・分散・規格超過確率を求める",
            "学習済みGPで予測不確実性を含める",
        ),
    )
    quadrature = uq["quadrature"]
    torch.testing.assert_close(quadrature.mean, quadrature.mean.new_tensor(1.5))
    torch.testing.assert_close(quadrature.variance, quadrature.mean.new_tensor(5 / 12))
    assert abs(uq["qmc"].mean.item() - 1.5) < 0.03
    assert abs(uq["risk"].probability.item() - 0.5) < 0.05
    predictive = uq["predictive"]
    torch.testing.assert_close(
        predictive.variance, predictive.input_variance + predictive.conditional_variance
    )
    torch.testing.assert_close(predictive.input_variance, uq["input_only"].variance)
    assert predictive.quantiles.shape == (2,)
    assert torch.isfinite(predictive.quantiles).all()

    sensitivity = _execute_sections(
        UQ_SENSITIVITY,
        ("最小例\uff1a局所微分と大域分散寄与を比較する", "学習済みGPに適用する"),
        namespace=uq,
    )
    gradient = sensitivity["gradient"]
    torch.testing.assert_close(gradient, gradient.new_tensor([2.0, 1.0]))
    torch.testing.assert_close(sensitivity["derivatives"].indices, gradient.new_tensor([4.0, 1.0]))
    sobol = sensitivity["sobol"]
    expected = gradient.new_tensor([0.8, 0.2])
    torch.testing.assert_close(sobol.first_order, expected, atol=0.03, rtol=0)
    torch.testing.assert_close(sobol.total_order, expected, atol=0.03, rtol=0)
    assert sobol.n_evaluations == 4096
    assert sensitivity["gp_gradient"].shape == (2,)
    assert torch.isfinite(sensitivity["gp_gradient"]).all()
    assert torch.isfinite(sensitivity["gp_sobol"].first_order).all()


def test_specialist_public_exports_are_documented() -> None:
    """Keep specialist guide inventories aligned with explicit public exports."""
    inventories = {
        "visualization": ("visualization.md",),
        "inverse": ("38_inverse_problems.md",),
        "uq": ("34_uncertainty_quantification.md", "36_uq_active_learning_robust_bo.md"),
        "sensitivity": ("35_sensitivity_analysis.md",),
        "causal": ("28_causal_bayesian_optimization.md",),
        "temporal": ("README.md",),
        "physics": (
            "physics_informed_foundation.md",
            "physics_discrepancy.md",
            "physics_kernels.md",
            "physics_derivatives.md",
            "physics_operators.md",
            "physics_calibration.md",
            "physics_multifidelity.md",
            "physics_symbolic.md",
            "physics_temporal.md",
        ),
        "acquisition/active_learning": (
            "acquisition/05_information_theoretic.md",
            "acquisition/09_active_learning.md",
            "acquisition/10_level_set.md",
            "acquisition/13_classification_active_learning.md",
        ),
    }
    for module, guides in inventories.items():
        source = ROOT / "src/robotorchan" / module / "__init__.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        (exports,) = (
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
        )
        assert exports
        documentation = "\n".join(
            (ROOT / "docs/guide" / guide).read_text(encoding="utf-8") for guide in guides
        )
        documented = set(re.findall(r"\b\w+\b", documentation))
        missing = set(exports) - documented
        assert not missing, f"{module}: undocumented public exports {sorted(missing)}"
