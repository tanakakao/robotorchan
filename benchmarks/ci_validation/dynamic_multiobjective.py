import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
rows = [json.loads(line) for line in (root / "multiobjective.jsonl").read_text().splitlines()]
expected = {
    (s, d, m)
    for s in (10, 11, 12)
    for d in (0.0, 0.2)
    for m in ("random", "unconstrained", "constrained")
}
assert len(rows) == len(expected)
assert {(r["seed"], r["delay"], r["method"]) for r in rows} == expected
groups = defaultdict(dict)
metrics = (
    "mean_feasible_hv",
    "mean_grid_hv_gap",
    "violation_rate",
    "total_violation",
    "elapsed_seconds",
)
for row in rows:
    assert len(row["feasible_hv_curve"]) == len(row["grid_hv_gap_curve"]) == row["rounds"]
    assert 0 <= row["violation_rate"] <= 1
    assert math.isclose(statistics.mean(row["feasible_hv_curve"]), row["mean_feasible_hv"])
    for metric in metrics:
        value = row[metric]
        assert math.isfinite(value) and value >= 0
        groups[row["delay"], row["method"], metric][row["seed"]] = value
with (root / "multiobjective_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "delay",
            "method",
            "metric",
            "n",
            "mean",
            "sd",
            "reference",
            "paired_difference_mean",
            "paired_difference_sd",
        ]
    )
    for key, by_seed in sorted(groups.items()):
        delay, method, metric = key
        baseline = groups[delay, "random", metric]
        assert set(by_seed) == set(baseline) == {10, 11, 12}
        values = list(by_seed.values())
        diff = [v - baseline[s] for s, v in by_seed.items()]
        writer.writerow(
            [
                *key,
                len(values),
                statistics.mean(values),
                statistics.stdev(values),
                "random",
                statistics.mean(diff),
                statistics.stdev(diff),
            ]
        )
print(f"Verified {len(rows)} constrained multiobjective records")
