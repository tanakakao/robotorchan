import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
rows = [json.loads(line) for line in (root / "decomposition.jsonl").read_text().splitlines()]
expected = {(s, c, m) for s in (10, 11, 12)
            for c in ("fixed_period", "changing_period")
            for m in ("periodic", "locally_periodic")}
assert len(rows) == len(expected)
assert {(r["seed"], r["scenario"], r["method"]) for r in rows} == expected
groups = defaultdict(list)
for row in rows:
    for metric in ("component_rmse", "component_shape_rmse", "component_coverage"):
        for name, value in zip(row["components"], row[metric], strict=True):
            assert math.isfinite(value)
            if metric == "component_coverage":
                assert 0 <= value <= 1
            groups[row["scenario"], row["method"], name, metric].append(value)
    for metric in ("latent_total_rmse", "fit_seconds", "prediction_seconds"):
        assert math.isfinite(row[metric])
        groups[row["scenario"], row["method"], "total", metric].append(row[metric])
with (root / "decomposition_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["scenario", "method", "component", "metric", "n", "mean", "sd"])
    for key, values in sorted(groups.items()):
        assert len(values) == 3
        writer.writerow([*key, len(values), statistics.mean(values), statistics.stdev(values)])
