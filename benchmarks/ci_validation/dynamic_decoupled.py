import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
rows = [json.loads(line) for line in (root / "decoupled.jsonl").read_text().splitlines()]
expected = {
    (s, d, m)
    for s in (10, 11, 12)
    for d in (0.7, 0.85)
    for m in ("coupled_high", "cost_aware", "deadline_aware")
}
assert len(rows) == len(expected)
assert {(r["seed"], r["deadline"], r["method"]) for r in rows} == expected
groups = defaultdict(dict)
for row in rows:
    assert 0 < row["cost"] <= row["budget"]
    assert 0 <= row["timely_outputs"] <= row["paid_outputs"] <= 2
    assert row["fidelity"] in (0.5, 1.0)
    for metric in (
        "rmse",
        "initial_rmse",
        "mean_variance",
        "cost",
        "paid_outputs",
        "timely_outputs",
    ):
        value = row[metric]
        assert math.isfinite(value) and value >= 0
        groups[row["deadline"], row["method"], metric][row["seed"]] = value
with (root / "decoupled_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "deadline",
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
        deadline, method, metric = key
        baseline = groups[deadline, "coupled_high", metric]
        assert set(by_seed) == set(baseline) == {10, 11, 12}
        values = list(by_seed.values())
        diff = [v - baseline[s] for s, v in by_seed.items()]
        writer.writerow(
            [
                *key,
                len(values),
                statistics.mean(values),
                statistics.stdev(values),
                "coupled_high",
                statistics.mean(diff),
                statistics.stdev(diff),
            ]
        )
print(f"Verified {len(rows)} decoupled multifidelity records")
