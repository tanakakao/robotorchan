"""Load the concrete slump measurements and summarize constrained trial histories."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from benchmarks.cross_library.case_studies.real_data_comparison import (

    SOURCES,

    Pool,

    build_pool,

    read_source,

)


def load_slump(benchmark_dir: Path, cache_dir: Path) -> tuple[pd.DataFrame, Pool]:
    """Use the published feature scaling, candidate order, and checked offline CSV."""
    snapshot = benchmark_dir / "data/slump.csv.gz"
    raw = read_source("slump", cache_dir, snapshot=snapshot if snapshot.is_file() else None)
    recipes = raw.iloc[:, 1:8].rename_axis("candidate_id")
    return recipes, build_pool("slump", raw)


def constrained_trace(history: pd.DataFrame, initial: int, optimum: float) -> pd.DataFrame:
    """Keep feasibility failures and missing incumbents visible across the budget."""
    trace = history.copy()
    passed = trace["passed"].astype(bool)
    trace["best_passing_MPa"] = trace["strength_MPa"].where(passed).cummax().ffill()
    trace["regret_MPa"] = optimum - trace["best_passing_MPa"]
    trace["found_passing"] = passed.cummax()
    adaptive = trace["evaluations"].gt(initial)
    trace["violation_rate"] = (~passed[adaptive]).expanding().mean()
    return trace


def check_source_checksum(sha256: str) -> None:
    """Verify that the saved benchmark used the same raw measurements."""
    if sha256 != SOURCES["slump"][1]:
        raise ValueError("The published benchmark refers to a different SLUMP data source.")
