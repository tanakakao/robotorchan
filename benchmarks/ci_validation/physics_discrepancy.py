import csv
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

root = Path("physics-output")
seeds = (0, 1, 2)
scenarios = ("accurate", "biased", "wrong_trend")
methods = ("physics", "gp", "additive", "multiplicative", "affine")
regions = ("interpolation", "extrapolation")
metrics = ("rmse", "mae", "latent_nlpd", "coverage95", "width95")
rows = [json.loads(line) for line in (root / "raw.jsonl").read_text().splitlines()]
expected = set(itertools.product(seeds, scenarios, methods, regions))
keys = ("seed", "scenario", "method", "region")
assert len(rows) == len(expected)
assert {tuple(row[key] for key in keys) for row in rows} == expected
groups = defaultdict(dict)
for row in rows:
    assert row["n"] == 8 and row["maxiter"] == 30 and row["noise_std"] == 0.02
    for metric in metrics:
        value = row[metric]
        if row["method"] == "physics" and metric not in ("rmse", "mae"):
            assert value is None
        else:
            assert value is not None and math.isfinite(value)
            if metric == "coverage95":
                assert 0 <= value <= 1
            elif metric != "latent_nlpd":
                assert value >= 0
        groups[row["scenario"], row["method"], row["region"], metric][row["seed"]] = value

with (
    (root / "summary.csv").open("w", newline="") as stream,
    (root / "paired.csv").open("w", newline="") as paired_stream,
):
    writer = csv.writer(stream)
    paired = csv.writer(paired_stream)
    writer.writerow(["scenario", "method", "region", "metric", "n", "mean", "sd"])
    paired.writerow(
        ["scenario", "method", "region", "metric", "reference", "n_pairs", "mean_difference", "sd"]
    )
    for key, by_seed in sorted(groups.items()):
        assert set(by_seed) == set(seeds)
        values = [v for v in by_seed.values() if v is not None]
        writer.writerow(
            [
                *key,
                len(values),
                statistics.mean(values) if values else "",
                statistics.stdev(values) if len(values) > 1 else "",
            ]
        )
        scenario, method, region, metric = key
        reference = groups[scenario, "gp", region, metric]
        diffs = [
            v - reference[s]
            for s, v in by_seed.items()
            if v is not None and reference[s] is not None
        ]
        paired.writerow(
            [
                *key,
                "gp",
                len(diffs),
                statistics.mean(diffs) if diffs else "",
                statistics.stdev(diffs) if len(diffs) > 1 else "",
            ]
        )
print(f"Verified {len(rows)} physics discrepancy records")
print((root / "summary.csv").read_text())
