"""Run paired physical assimilation and domain adaptation pilots."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from robotorchan.benchmarks import physical_assimilation as assimilation
from robotorchan.benchmarks import physical_domain_adaptation as adaptation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--ensemble-size", type=int, default=128)
    parser.add_argument("--n-source", type=int, default=16)
    parser.add_argument("--n-target", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        parser.error("Require at least two distinct seeds.")

    rows = []
    expected = set()
    for seed in seeds:
        for scenario in assimilation.SCENARIOS:
            for method in assimilation.METHODS:
                row = assimilation.run_assimilation_benchmark(
                    method=method,
                    scenario=scenario,
                    seed=seed,
                    n=args.n,
                    ensemble_size=args.ensemble_size,
                )
                rows.append(dict(row, kind="assimilation", ensemble_size=args.ensemble_size))
                expected.add(("assimilation", scenario, method, seed))
        for scenario in adaptation.SCENARIOS:
            for method in adaptation.METHODS:
                row = adaptation.run_domain_adaptation_benchmark(
                    method=method,
                    scenario=scenario,
                    seed=seed,
                    n_source=args.n_source,
                    n_target=args.n_target,
                )
                rows.append(dict(row, kind="domain", evaluation="prequential"))
                expected.add(("domain", scenario, method, seed))

    keys = ("kind", "scenario", "method", "seed")
    if len(rows) != len(expected) or {tuple(row[k] for k in keys) for row in rows} != expected:
        raise ValueError("Missing or duplicate benchmark records.")
    groups = defaultdict(dict)
    metrics = {
        "assimilation": ("rmse", "mae", "gaussian_nlpd", "coverage_95", "seconds"),
        "domain": (
            "rmse",
            "mae",
            "early_rmse",
            "latent_gaussian_nlpd",
            "latent_coverage_95",
            "seconds",
        ),
    }
    for row in rows:
        kind, scenario, method, seed = (row[k] for k in keys)
        for metric in metrics[kind]:
            value = row[metric]
            undefined = method in ("physical", "weak_4dvar") and (
                "nlpd" in metric or "coverage" in metric
            )
            if undefined:
                if value is not None:
                    raise ValueError(f"Unexpected probabilistic metric: {row}")
            elif value is None or not math.isfinite(value):
                raise ValueError(f"Invalid metric {metric}: {row}")
            elif "coverage" in metric and not 0 <= value <= 1:
                raise ValueError(f"Invalid coverage: {row}")
            elif "nlpd" not in metric and value < 0:
                raise ValueError(f"Negative metric {metric}: {row}")
            groups[kind, scenario, row["evaluation"], method, metric][seed] = value

    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    (root / "raw.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    with (
        (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream,
        (root / "paired.csv").open("w", newline="", encoding="utf-8") as paired_stream,
    ):
        writer = csv.writer(stream)
        paired = csv.writer(paired_stream)
        header = ["kind", "scenario", "evaluation", "method", "metric"]
        writer.writerow([*header, "n", "mean", "sd"])
        paired.writerow([*header, "reference", "n_pairs", "mean_difference", "sd"])
        for key, by_seed in sorted(groups.items()):
            if set(by_seed) != set(seeds):
                raise ValueError("Incomplete seed coverage.")
            values = [v for v in by_seed.values() if v is not None]
            writer.writerow([*key, *summarize(values)])
            kind, scenario, evaluation, method, metric = key
            reference = "ekf" if kind == "assimilation" else "target_only"
            reference_key = (kind, scenario, evaluation, reference, metric)
            if method == reference or reference_key not in groups:
                continue
            baseline = groups[reference_key]
            diffs = [
                v - baseline[s]
                for s, v in by_seed.items()
                if v is not None and baseline[s] is not None
            ]
            paired.writerow([*key, reference, *summarize(diffs)])

    print(f"Verified {len(rows)} physical assimilation and domain benchmark records")
    for name in ("summary.csv", "paired.csv", "raw.jsonl"):
        print(f"BEGIN {name}")
        print((root / name).read_text(encoding="utf-8"), end="")
        print(f"END {name}")


def summarize(values):
    return [
        len(values),
        statistics.mean(values) if values else "",
        statistics.stdev(values) if len(values) > 1 else "",
    ]


if __name__ == "__main__":
    main()
