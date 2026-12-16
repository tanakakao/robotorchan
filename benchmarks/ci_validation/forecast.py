import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from robotorchan.benchmarks.temporal_forecast import KERNEL_METHODS, METHODS, SCENARIOS

root = Path("temporal-output")
rows = [json.loads(line) for line in (root / "forecast.jsonl").read_text().splitlines()]
expected = {(s, c, m) for s in (10, 11, 12) for c in SCENARIOS for m in METHODS + KERNEL_METHODS}
actual = {(r["seed"], r["scenario"], r["method"]) for r in rows}
assert actual == expected and len(rows) == len(expected)
assert all(r["status"] == "success" for r in rows)
assert all(r["environment"]["revision"] for r in rows)
groups = defaultdict(dict)
metrics = ("rmse", "mae", "gaussian_nlpd", "coverage", "interval_width", "crps")
for row in rows:
    for metric in metrics:
        values = row[metric]
        if values is None:
            values = [[None]] * row["settings"]["horizons"]
        for horizon, channels in enumerate(values, start=1):
            groups[row["scenario"], row["method"], metric, horizon][row["seed"]] = channels[0]
    groups[row["scenario"], row["method"], "elapsed_seconds", 0][row["seed"]] = row[
        "elapsed_seconds"
    ]
    energy = row["energy_score"]
    groups[row["scenario"], row["method"], "energy_score", 0][row["seed"]] = (
        statistics.mean(energy) if energy is not None else None
    )


def finite(values):
    return [v for v in values if v is not None and math.isfinite(v)]


with (
    (root / "forecast_summary.csv").open("w", newline="") as stream,
    (root / "forecast_paired.csv").open("w", newline="") as paired_stream,
):
    writer = csv.writer(stream)
    paired = csv.writer(paired_stream)
    writer.writerow(
        ["scenario", "method", "metric", "horizon", "n_total", "n_finite", "mean", "sd"]
    )
    paired.writerow(
        ["scenario", "method", "metric", "horizon", "reference", "n_pairs", "mean_difference", "sd"]
    )
    for key, by_seed in sorted(groups.items()):
        assert len(by_seed) == 3
        values = finite(by_seed.values())
        writer.writerow(
            [
                *key,
                len(by_seed),
                len(values),
                statistics.mean(values) if values else "",
                statistics.stdev(values) if len(values) > 1 else "",
            ]
        )
        scenario, method, metric, horizon = key
        reference = groups[scenario, "joint", metric, horizon]
        differences = [
            v - reference[s] for s, v in by_seed.items() if finite([v]) and finite([reference[s]])
        ]
        paired.writerow(
            [
                *key,
                "joint",
                len(differences),
                statistics.mean(differences) if differences else "",
                statistics.stdev(differences) if len(differences) > 1 else "",
            ]
        )
