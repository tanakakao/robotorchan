"""Keep the public unified API example runnable as documented."""

import re
import runpy
from pathlib import Path

import torch


def test_documented_unified_api_example_runs_end_to_end() -> None:
    """Validate the published example against actual model and optimizer APIs."""
    example = Path(__file__).resolve().parents[2] / "examples" / "unified_api_workflow.py"
    runpy.run_path(str(example), run_name="__main__")


def test_documented_quickstart_runs_end_to_end(tmp_path: Path) -> None:
    """Run the actual first two Python blocks of the published quickstart."""
    doc = Path(__file__).resolve().parents[2] / "docs" / "getting_started" / "quickstart.md"
    blocks = re.findall(r"```python\n(.*?)\n```", doc.read_text(encoding="utf-8"), re.DOTALL)
    assert len(blocks) >= 2
    assert "SingleTaskGP" in blocks[0]
    assert "qLogExpectedImprovement" in blocks[1]
    example = tmp_path / "quickstart.py"
    example.write_text("\n\n".join(blocks[:2]) + "\n", encoding="utf-8")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        result = runpy.run_path(str(example), run_name="__main__")

    candidates, score = result["candidates"], result["score"]
    bounds, posterior = result["bounds"], result["posterior"]
    assert posterior.mean.shape == (5, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    assert candidates.shape == (2, 2)
    assert torch.isfinite(candidates).all()
    assert torch.isfinite(score).all()
    assert ((candidates >= bounds[0]) & (candidates <= bounds[1])).all()


def test_documented_mixed_space_runs_end_to_end(tmp_path: Path) -> None:
    """Verify both documented mixed-domain entry points on the same legal domain."""
    doc = Path(__file__).resolve().parents[2] / "docs" / "optimization" / "mixed-variable-space.md"
    blocks = re.findall(r"```python\n(.*?)\n```", doc.read_text(encoding="utf-8"), re.DOTALL)
    assert len(blocks) >= 2
    assert "MixedSingleTaskGP" in blocks[0]
    assert "variable_space=space" in blocks[1]
    example = tmp_path / "mixed.py"
    example.write_text("\n\n".join(blocks[:2]) + "\n", encoding="utf-8")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        result = runpy.run_path(str(example), run_name="__main__")

    bounds = result["bounds"]
    for candidate_key, score_key in (
        ("candidates", "score"),
        ("reused_candidates", "reused_score"),
    ):
        candidate, score = result[candidate_key], result[score_key]
        assert candidate.shape == (1, 3)
        assert torch.isfinite(candidate).all()
        assert torch.isfinite(score).all()
        assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()
        assert candidate[0, 1].item() in (0, 1)
        assert candidate[0, 2].item() in (0, 1, 2)
