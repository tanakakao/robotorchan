"""Read and check the published engineering catalogs and replay summaries."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from benchmarks.cross_library.case_studies.real_data_comparison import (

    SOURCES,

    Pool,

    build_pool,

    read_source,

)


def load_engineering_case(benchmark_dir: Path, cache: Path, case: str) -> tuple[pd.DataFrame, Pool]:
    """Verify the raw data and use the benchmark's candidate ordering and preprocessing."""
    snapshot = benchmark_dir / "data" / f"{case}.csv.gz"
    raw = read_source(case, cache, snapshot=snapshot if snapshot.is_file() else None)
    return raw, build_pool(case, raw)


def published_engineering_results(
    archive: Path, case: str, pool: Pool, manifest: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recompute the saved benchmark curves and paired intervals from validated trials."""
    from benchmarks.cross_library.case_studies.real_data_comparison_report import summarize, verify

    spec = manifest["cases"][case]
    if spec["source_sha256"] != SOURCES[case][1] or spec["candidates"] != len(pool.x):
        raise ValueError("The published manifest refers to a different catalog.")
    feasible = pool.feasible(pool.y)
    optimum = pool.objective_sign * pool.y[feasible, 0].max().item()
    if spec["pool_best"] != optimum or spec["feasible_candidates"] != int(feasible.sum()):
        raise ValueError("The published manifest differs from the catalog outcomes.")
    rows = {}
    expected = {
        (case, method, seed) for method in manifest["methods"] for seed in manifest["seeds"]
    }
    with (archive / f"{case}.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            key = (row["case"], row["method"], row["seed"])
            if key not in expected or key in rows or row["status"] not in {"ok", "error"}:
                raise ValueError(f"Unexpected trial: {key}.")
            verify(row, pool, manifest)
            rows[key] = row
    if rows.keys() != expected:
        raise ValueError("The published campaign is incomplete.")

    summary, paired, curves = summarize({**manifest, "cases": {case: spec}}, rows)
    tables = []
    for filename, records, keys in (
        ("summary.csv", summary, ["method", "metric"]),
        ("curves.csv", curves, ["method", "evaluations"]),
        ("paired.csv", paired, ["method", "reference", "metric"]),
    ):
        saved = pd.read_csv(archive / filename).loc[lambda table: table["case"].eq(case)]
        archived = saved.sort_values(keys).reset_index(drop=True)
        recomputed = pd.DataFrame(records).reindex(columns=saved.columns)
        recomputed = recomputed.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(recomputed, archived, check_dtype=False, atol=1e-10)
        tables.append(recomputed)
    return tables[0], tables[1], tables[2]
