import csv
import json
import math
import platform
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from robotorchan.benchmarks.temporal.scalability import (
    benchmark_block_temporal_gp,
    benchmark_ski_approximation,
    benchmark_structured_matmul,
    benchmark_temporal_gp_isolated,
    benchmark_temporal_sensitivity,
)

root = Path("temporal-output")
seeds = (10, 11, 12)
sizes = (64, 256, 1024)
methods = ("exact", "ski", "svgp", "local", "state_space")
settings = {
    "n_test": 24,
    "num_inducing": 32,
    "grid_size": 128,
    "local_size": 64,
    "steps": 5,
    "repeats": 3,
}
(root / "manifest.json").write_text(
    json.dumps(
        {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "seeds": seeds,
            "sizes": sizes,
            "methods": methods,
            "settings": settings,
            "sensitivity": {
                "n_train": 128,
                "inducing": [8, 16, 32],
                "grid": [32, 64, 128],
                "local": [16, 32, 64],
            },
            "ski_diagnostic": {"n_train": 64, "n_test": 24, "grid_sizes": [16, 32, 64, 128]},
            "matmul": {"time_sizes": [32, 128, 256], "task_size": 4, "repeats": 5},
            "block": {"n_train": 32, "n_test": 12, "n_tasks": 3, "steps": 5},
        },
        indent=2,
    )
)


def append(name, row):
    with (root / f"{name}.jsonl").open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


rows = []
metrics = (
    "fit_seconds",
    "cold_seconds",
    "warm_seconds",
    "rmse",
    "nlpd",
    "coverage_95",
    "peak_rss_bytes",
)
for seed in seeds:
    for size in sizes:
        for method in methods:
            (result,) = benchmark_temporal_gp_isolated(
                n_train=size, seed=seed, methods=(method,), **settings
            )
            row = dict(asdict(result), seed=seed)
            assert all(row[m] is not None and math.isfinite(row[m]) for m in metrics)
            assert row["peak_rss_bytes"] > 0 and 0 <= row["coverage_95"] <= 1
            append("scaling", row)
            rows.append(row)
    for row in benchmark_temporal_sensitivity(n_train=128, seed=seed, **settings):
        append("sensitivity", dict(row, seed=seed))
    for row in benchmark_block_temporal_gp(seed=seed, steps=5):
        append("block", dict(row, seed=seed))
assert len(rows) == len(seeds) * len(sizes) * len(methods)
assert {(r["seed"], r["n_train"], r["method"]) for r in rows} == {
    (s, n, m) for s in seeds for n in sizes for m in methods
}
groups = defaultdict(dict)
for row in rows:
    for metric in metrics:
        groups[row["n_train"], row["method"], metric][row["seed"]] = row[metric]
with (root / "scaling_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "n_train",
            "method",
            "metric",
            "n",
            "mean",
            "sd",
            "paired_difference_vs_exact",
            "paired_difference_sd",
        ]
    )
    for key, by_seed in sorted(groups.items()):
        size, method, metric = key
        reference = groups[size, "exact", metric]
        assert set(by_seed) == set(reference) == set(seeds)
        values = list(by_seed.values())
        differences = [v - reference[s] for s, v in by_seed.items()]
        writer.writerow(
            [
                *key,
                len(values),
                statistics.mean(values),
                statistics.stdev(values),
                statistics.mean(differences),
                statistics.stdev(differences),
            ]
        )
for row in benchmark_ski_approximation():
    append("ski_approximation", row)
for row in benchmark_structured_matmul(time_sizes=(32, 128, 256)):
    assert row["relative_error"] < 1e-10
    append("structured_matmul", row)
for name, count in (
    ("sensitivity", 27),
    ("block", 6),
    ("ski_approximation", 4),
    ("structured_matmul", 6),
):
    assert len((root / f"{name}.jsonl").read_text().splitlines()) == count
print(f"Verified {len(rows)} scaling records plus 43 diagnostic records")
