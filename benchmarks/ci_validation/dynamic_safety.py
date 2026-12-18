import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
rows = [json.loads(line) for line in (root / "safety.jsonl").read_text().splitlines()]
expected = {
    (s, c, m)
    for s in (10, 11, 12)
    for c in ("drift", "jump")
    for m in ("ucb", "screen_beta1", "screen_beta4")
}
assert len(rows) == len(expected)
assert {(r["seed"], r["scenario"], r["method"]) for r in rows} == expected
groups = defaultdict(dict)
for row in rows:
    assert row["launched"] + row["abstentions"] == row["opportunities"] == 6
    assert len(row["records"]) == row["opportunities"]
    assert 0 <= row["violations"] <= row["launched"]
    if row["launched"]:
        assert math.isclose(row["violation_rate"], row["violations"] / row["launched"])
    else:
        assert row["violation_rate"] is None
    for metric in (
        "launched",
        "abstentions",
        "violations",
        "violation_rate",
        "total_violation",
        "mean_feasible_utility",
        "elapsed_seconds",
    ):
        value = row[metric]
        assert value is None or (math.isfinite(value) and value >= 0)
        groups[row["scenario"], row["method"], metric][row["seed"]] = value
with (root / "safety_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "scenario",
            "method",
            "metric",
            "n_total",
            "n_finite",
            "mean",
            "sd",
            "reference",
            "n_pairs",
            "paired_difference_mean",
            "paired_difference_sd",
        ]
    )
    for key, by_seed in sorted(groups.items()):
        scenario, method, metric = key
        baseline = groups[scenario, "ucb", metric]
        assert set(by_seed) == set(baseline) == {10, 11, 12}
        values = [v for v in by_seed.values() if v is not None]
        diff = [
            v - baseline[s] for s, v in by_seed.items() if v is not None and baseline[s] is not None
        ]
        writer.writerow(
            [
                *key,
                len(by_seed),
                len(values),
                statistics.mean(values) if values else "",
                statistics.stdev(values) if len(values) > 1 else "",
                "ucb",
                len(diff),
                statistics.mean(diff) if diff else "",
                statistics.stdev(diff) if len(diff) > 1 else "",
            ]
        )
print(f"Verified {len(rows)} dynamic safety records")
