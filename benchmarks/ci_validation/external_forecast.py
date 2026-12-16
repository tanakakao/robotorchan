import csv
import json
import math
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
base = []
for dataset, file in (("air_quality", "air_quality.jsonl"), ("power", "power.jsonl")):
    for line in (root / file).read_text().splitlines():
        block = json.loads(line)
        column = block.get("column", "Global_active_power")
        base.extend(
            dict(h, dataset=dataset, column=column, elapsed_seconds=block["elapsed_seconds"])
            for h in block["horizons"]
        )
external = []
for line in (root / "external_forecast.jsonl").read_text().splitlines():
    block = json.loads(line)
    external.extend(
        dict(
            h,
            dataset=block["dataset"],
            column=block["column"],
            elapsed_seconds=block["elapsed_seconds"],
        )
        for h in block["horizons"]
    )


def key(r):
    return (r["dataset"], r["column"], r["start_hour"], r["horizon_hours"])


targets = {}
for r in base:
    assert targets.setdefault(key(r), (r["count"], r["origins"])) == (r["count"], r["origins"])
methods = ("sarimax_ar1", "sarimax_daily", "sklearn_matern")
expected = {(k, m) for k in targets for m in methods}
assert len(base) == 432 and len(external) == len(expected) == 216
assert {(key(r), r["method"]) for r in external} == expected
for r in external:
    assert targets[key(r)] == (r["count"], r["origins"])
    for metric in ("rmse", "mae", "gaussian_nlpd", "coverage", "crps"):
        assert math.isfinite(r[metric]) if r["count"] else r[metric] is None
    if r["count"]:
        assert 0 <= r["coverage"] <= 1
    assert math.isfinite(r["elapsed_seconds"]) and r["elapsed_seconds"] >= 0
rows = base + external
with (root / "external_forecast_comparison.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
groups = defaultdict(list)
for r in rows:
    groups[r["dataset"], r["column"], r["method"], r["horizon_hours"]].append(r)
with (root / "external_forecast_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "dataset",
            "column",
            "method",
            "horizon_hours",
            "count",
            "rmse",
            "mae",
            "gaussian_nlpd",
            "coverage",
            "crps",
        ]
    )
    for k, group in sorted(groups.items()):
        scores = []
        for metric in ("rmse", "mae", "gaussian_nlpd", "coverage", "crps"):
            valid = [r for r in group if r[metric] is not None and r["count"]]
            n = sum(r["count"] for r in valid)
            if not n:
                scores.append("")
            elif metric == "rmse":
                scores.append(math.sqrt(sum(r[metric] ** 2 * r["count"] for r in valid) / n))
            else:
                scores.append(sum(r[metric] * r["count"] for r in valid) / n)
        writer.writerow([*k, sum(r["count"] for r in group), *scores])
print("Verified 216 external horizon records against 432 existing horizon records")
