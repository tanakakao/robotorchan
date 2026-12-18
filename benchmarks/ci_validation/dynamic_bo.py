import csv
import itertools
import json
import math
import statistics
from pathlib import Path

from robotorchan.benchmarks.dynamic_bo import (
    BASELINES,
    METHODS,
    SCENARIOS,
    run_dynamic_benchmark,
    summarize_dynamic_benchmark,
)

root = Path("temporal-output")
seeds = (10, 11, 12)
profiles = ((0.0, 1.0, 0.0), (0.15, 1.0, 0.0), (0.0, 1.5, 0.0), (0.0, 1.0, 0.05))
options = {"rounds": 6, "num_candidates": 32, "fit_steps": 5}
methods = METHODS + BASELINES
manifest = {
    "seeds": seeds,
    "scenarios": SCENARIOS,
    "methods": methods,
    "profile_fields": ["delay", "speed", "noise"],
    "profiles": profiles,
    "settings": options,
}
(root / "manifest.json").write_text(json.dumps(manifest, indent=2))
rows = []
with (root / "dynamic_bo.jsonl").open("w") as stream:
    for scenario, seed, (delay, speed, noise), method in itertools.product(
        SCENARIOS, seeds, profiles, methods
    ):
        (row,) = run_dynamic_benchmark(
            scenario=scenario,
            seed=seed,
            delay=delay,
            speed=speed,
            noise=noise,
            methods=(method,),
            **options,
        )
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        rows.append(row)
keys = ("scenario", "delay", "speed", "noise", "method")
expected = {
    (s, c, d, v, n, m) for s in seeds for c in SCENARIOS for d, v, n in profiles for m in methods
}
assert len(rows) == len(expected)
assert {(r["seed"], *(r[k] for k in keys)) for r in rows} == expected
groups = {}
for row in rows:
    assert len(row["instantaneous_regret"]) == options["rounds"]
    assert all(v >= 0 and math.isfinite(v) for v in row["instantaneous_regret"])
    assert math.isclose(
        sum(row["instantaneous_regret"]), row["cumulative_regret"], rel_tol=1e-9, abs_tol=1e-12
    )
    assert math.isclose(row["cumulative_regret_curve"][-1], row["cumulative_regret"])
    groups.setdefault(tuple(row[k] for k in keys), {})[row["seed"]] = row
summary = summarize_dynamic_benchmark(rows)
with (root / "dynamic_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
with (
    (root / "dynamic_curves.csv").open("w", newline="") as stream,
    (root / "dynamic_paired.csv").open("w", newline="") as paired_stream,
):
    writer = csv.writer(stream)
    paired = csv.writer(paired_stream)
    writer.writerow([*keys, "round", "n", "mean", "sd"])
    paired.writerow([*keys, "reference", "metric", "n_pairs", "mean_difference", "sd"])
    for key, by_seed in sorted(groups.items()):
        assert set(by_seed) == set(seeds)
        for i in range(options["rounds"]):
            values = [r["cumulative_regret_curve"][i] for r in by_seed.values()]
            writer.writerow(
                [*key, i + 1, len(values), statistics.mean(values), statistics.stdev(values)]
            )
        for reference in ("static", "sobol"):
            baseline = groups[(*key[:-1], reference)]
            for metric in ("cumulative_regret", "tracking_error", "elapsed_seconds"):
                diff = [r[metric] - baseline[s][metric] for s, r in by_seed.items()]
                paired.writerow(
                    [
                        *key,
                        reference,
                        metric,
                        len(diff),
                        statistics.mean(diff),
                        statistics.stdev(diff),
                    ]
                )
print(f"Verified {len(rows)} dynamic BO records")
