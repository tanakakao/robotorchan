import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
rows = [json.loads(line) for line in (root / "structured.jsonl").read_text().splitlines()]
methods = {
    "scalar": ("dense_matern", "state_space"),
    "multioutput": ("independent", "state_space_multioutput"),
    "spatiotemporal": ("joint", "product", "sum", "sum_product"),
}
expected = {(s, t, m) for s in (10, 11, 12) for t, ms in methods.items() for m in ms}
assert len(rows) == len(expected)
assert {(r["seed"], r["task"], r["method"]) for r in rows} == expected
groups = defaultdict(dict)
for row in rows:
    for metric in (
        "rmse",
        "mae",
        "gaussian_nlpd",
        "coverage",
        "crps",
        "energy_score",
        "fit_seconds",
        "prediction_seconds",
    ):
        value = row[metric]
        assert math.isfinite(value)
        if metric == "coverage":
            assert 0 <= value <= 1
        groups[row["task"], row["method"], metric][row["seed"]] = value
    assert (
        len(row["channel_rmse"])
        == {"scalar": 1, "multioutput": 2, "spatiotemporal": 3}[row["task"]]
    )
    for i, value in enumerate(row["channel_rmse"]):
        assert math.isfinite(value)
        groups[row["task"], row["method"], f"channel_{i}_rmse"][row["seed"]] = value
with (root / "structured_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "task",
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
        task, method, metric = key
        reference = methods[task][0]
        baseline = groups[task, reference, metric]
        assert set(by_seed) == set(baseline) == {10, 11, 12}
        values = list(by_seed.values())
        diff = [v - baseline[s] for s, v in by_seed.items()]
        writer.writerow(
            [
                *key,
                len(values),
                statistics.mean(values),
                statistics.stdev(values),
                reference,
                statistics.mean(diff),
                statistics.stdev(diff),
            ]
        )
print(f"Verified {len(rows)} structured temporal GP records")
