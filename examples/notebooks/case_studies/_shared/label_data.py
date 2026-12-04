"""Load the published label pools and validate saved classification comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import Tensor

from examples.notebooks.case_studies._shared.replay import FiniteReplay


def load_classification_case(
    data_dir: Path, case: str
) -> tuple[Tensor, Tensor, np.ndarray, np.ndarray, str]:
    """Load the checksummed archive and reproduce the original pool/test preprocessing."""
    if not (data_dir / f"{case}.zip").is_file():
        raise FileNotFoundError(f"Missing the published data snapshot for {case}.")
    if case == "steel":
        from benchmarks.cross_library.case_studies.real_data_learning_comparison import (
            SOURCES,
            design,
            load,
        )

        x, labels = load(case, data_dir)
        pool, test, _ = design(case, x, labels, seed=100)
        pool, test = pool.numpy(), test.numpy()
        scaled = StandardScaler().fit(x[pool]).transform(x)
        return torch.from_numpy(scaled), labels, pool, test, SOURCES[case][2]
    from benchmarks.cross_library.case_studies.observational_classification import SOURCES, load

    return (*load(case, data_dir), SOURCES[case][1])


def label_replay(x: Tensor, labels: Tensor, pool: np.ndarray, budget: int) -> FiniteReplay:
    """Reveal labels only for queried pool rows, guarding against test-label access."""
    allowed = set(pool.tolist())

    def measure(candidate_id: int) -> float:
        if candidate_id not in allowed:
            raise ValueError("Only pool labels may be acquired.")
        return float(labels[candidate_id].item())

    return FiniteReplay(x, measure, budget, outcome_columns=("label",))


def published_classification(
    archive: Path, data_dir: Path, case: str, manifest: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate the original trial logs and reproduce their aggregate intervals."""
    if case == "steel":
        from benchmarks.cross_library.case_studies.real_data_learning_comparison import load
        from benchmarks.cross_library.case_studies.real_data_learning_report import (
            aggregate,
            verify,
        )

        raw_x, y = load(case, data_dir)
        expected = {
            (method, seed) for method in manifest["methods"][case] for seed in manifest["seeds"]
        }
        rows = {}
        with (archive / "steel.jsonl").open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                key = (row["method"], row["seed"])
                if row["case"] != case or key not in expected or key in rows:
                    raise ValueError(f"Unexpected trial {key}.")
                verify(case, row, raw_x, y)
                rows[key] = row
        if rows.keys() != expected:
            raise ValueError("Missing steel trials.")
        tables = aggregate(case, manifest["seeds"], rows)
    else:
        from benchmarks.cross_library.case_studies.observational_classification_report import (
            read_trials,
            summarize,
        )

        tables = summarize(*read_trials(archive, data_dir))

    checked = []
    for filename, rows in zip(("summary.csv", "curves.csv", "paired.csv"), tables, strict=True):
        saved = pd.read_csv(archive / filename).loc[lambda table: table["case"].eq(case)]
        actual = pd.DataFrame(rows).loc[lambda table: table["case"].eq(case)]
        actual = actual.reindex(columns=saved.columns).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, saved.reset_index(drop=True), check_dtype=False)
        checked.append(actual)
    return checked[0], checked[1], checked[2]
