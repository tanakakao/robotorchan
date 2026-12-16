"""Validate and summarize the paired external physics pilot."""

import itertools
import json
import math
import statistics
from pathlib import Path

root = Path("physics-output")
seeds = range(5)
scenarios = ("aligned", "biased", "wrong_sign")
methods = ("gp", "mean_only", "mean_covariance")
metrics = ("rmse", "mae", "latent_nlpd", "coverage95", "width95")
rows = [json.loads(line) for line in (root / "external_raw.jsonl").read_text().splitlines()]
expected = set(itertools.product(seeds, scenarios, methods))
keys = ("seed", "scenario", "method")
indexed = {tuple(row[key] for key in keys): row for row in rows}
assert len(rows) == len(expected) and set(indexed) == expected
for row in rows:
    assert row["n"] == 8 and row["maxiter"] == 20 and row["noise_std"] == 0.02
    for metric in metrics:
        assert math.isfinite(row[metric])
        if metric == "coverage95":
            assert 0 <= row[metric] <= 1
        elif metric != "latent_nlpd":
            assert row[metric] >= 0
summary = []
for scenario, method, metric in itertools.product(scenarios, methods, metrics):
    values = [indexed[seed, scenario, method][metric] for seed in seeds]
    diffs = [
        indexed[seed, scenario, method][metric] - indexed[seed, scenario, "gp"][metric]
        for seed in seeds
    ]
    summary.append(
        dict(
            scenario=scenario,
            method=method,
            metric=metric,
            n=len(values),
            mean=statistics.mean(values),
            sd=statistics.stdev(values),
            paired_mean=statistics.mean(diffs),
            paired_sd=statistics.stdev(diffs),
        )
    )
(root / "external_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("EXTERNAL_PHYSICS_RAW_BEGIN")
print((root / "external_raw.jsonl").read_text(), end="")
print("EXTERNAL_PHYSICS_RAW_END")
print("EXTERNAL_PHYSICS_SUMMARY_BEGIN")
for row in summary:
    print(json.dumps(row))
print("EXTERNAL_PHYSICS_SUMMARY_END")
