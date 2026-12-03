"""Check archived label data and protect held-out labels from active acquisition."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks/cross_library"
sys.path[:0] = [str(ROOT), str(BENCH)]

from examples.notebooks.case_studies._shared.label_data import (  # noqa: E402
    label_replay,
    load_classification_case,
)


@pytest.mark.parametrize(
    ("case", "shape", "sizes", "classes"),
    [
        ("steel", (1941, 27), (1552, 389), 7),
        ("wine", (1599, 11), (1279, 320), 3),
        ("rice", (3810, 7), (3048, 762), 2),
    ],
)
def test_label_pool_and_evaluation_split(case, shape, sizes, classes):
    x, y, pool, test, sha = load_classification_case(BENCH / "data", case)
    report = (
        "results/case_studies/learning"
        if case == "steel"
        else "results/case_studies/observational_classification"
    )
    manifest = json.loads((BENCH / report / "manifest.json").read_text(encoding="utf-8"))
    assert sha in manifest["sources"][case]
    assert x.shape == shape and y.unique().tolist() == list(range(classes))
    assert (len(pool), len(test)) == sizes
    assert not np.intersect1d(pool, test).size
    assert np.array_equal(np.sort(np.r_[pool, test]), np.arange(len(x)))
    if case != "steel":
        groups = np.unique(x.numpy(), axis=0, return_inverse=True)[1].reshape(-1)
        assert not np.intersect1d(groups[pool], groups[test]).size
    center = x[pool].mean(dim=0)
    torch.testing.assert_close(center, torch.zeros_like(center), rtol=0, atol=1e-8)

    replay = label_replay(x, y, pool, budget=2)
    with pytest.raises(ValueError, match="pool labels"):
        replay.observe(int(test[0]))
    assert replay.training_data[1].shape == (0, 1)
    assert replay.observe(int(pool[0])) == y[pool[0]].item()
    assert replay.training_data[1].squeeze().item() == y[pool[0]].item()
