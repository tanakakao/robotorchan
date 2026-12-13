"""Paired synthetic physical temporal forecast pilot at equal observation budgets."""

import argparse
import csv
import itertools
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicsMean
from robotorchan.temporal import joint_forecast

METHODS = ("standard_gp", "correct_physics_gp", "wrong_physics_gp", "physics_only")
HORIZONS = ("short", "long")


def truth(t):
    return torch.exp(-0.8 * t) + 0.04 * torch.sin(5 * t)


def run_rows(seed, n, maxiter):
    generator = torch.Generator().manual_seed(seed)
    x = torch.linspace(0, 1, n, dtype=torch.double).unsqueeze(-1)
    noise = 0.02 * torch.randn(x.shape, dtype=x.dtype, generator=generator)
    y = truth(x) + noise
    query = torch.linspace(1.05, 3, 40, dtype=x.dtype).unsqueeze(-1)
    target = truth(query)
    rows = []
    for method in METHODS:
        torch.manual_seed(seed + 100)
        start = time.perf_counter()
        model = None
        if method != "physics_only":
            mean = None
            if method != "standard_gp":
                decay = 0.8 if method == "correct_physics_gp" else 0.2
                mean = PhysicsMean(lambda z, rate=decay: torch.exp(-rate * z[..., 0]))
            model = SingleTaskGP(
                x,
                y,
                train_Yvar=torch.full_like(y, 0.02**2),
                mean_module=mean,
                outcome_transform=None,
            )
            model.fit(optimizer_kwargs={"options": {"maxiter": maxiter}})
            model.eval()
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        with torch.no_grad():
            if model is None:
                prediction = torch.exp(-0.8 * query)
                variance = None
            else:
                forecast = joint_forecast(model, query)
                prediction = forecast.mean
                variance = forecast.variance.clamp_min(1e-12)
        prediction_seconds = time.perf_counter() - start
        for horizon, selection in zip(HORIZONS, (slice(0, 10), slice(10, None)), strict=True):
            error = prediction[selection] - target[selection]
            row = {
                "seed": seed,
                "n": n,
                "method": method,
                "horizon": horizon,
                "rmse": error.square().mean().sqrt().item(),
                "fit_seconds": fit_seconds,
                "prediction_seconds": prediction_seconds,
            }
            if variance is not None:
                v = variance[selection]
                radius = 1.959964 * v.sqrt()
                nlpd = 0.5 * (math.log(2 * math.pi) + v.log() + error.square() / v)
                row.update(
                    coverage95=(error.abs() <= radius).double().mean().item(),
                    width95=(2 * radius).mean().item(),
                    nlpd=nlpd.mean().item(),
                )
            rows.append(row)
    return rows


def write_results(rows, output, seeds, budgets):
    keys = ("seed", "n", "method", "horizon")
    expected = set(itertools.product(seeds, budgets, METHODS, HORIZONS))
    if {tuple(row[k] for k in keys) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate benchmark records.")
    groups = defaultdict(dict)
    for row in rows:
        for metric, value in row.items():
            if metric in keys:
                continue
            if not math.isfinite(value) or (metric != "nlpd" and value < 0):
                raise ValueError(f"Invalid metric: {metric}")
            if metric == "coverage95" and value > 1:
                raise ValueError("Invalid coverage.")
            groups[(row["n"], row["method"], row["horizon"], metric)][row["seed"]] = value
    output.mkdir(parents=True, exist_ok=True)
    (output / "raw.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    with (
        (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream,
        (output / "paired.csv").open("w", newline="", encoding="utf-8") as paired_stream,
    ):
        writer, paired = csv.writer(stream), csv.writer(paired_stream)
        columns = ["n", "method", "horizon", "metric"]
        writer.writerow([*columns, "n_seeds", "mean", "sd"])
        paired.writerow([*columns, "reference_method", "n_pairs", "mean_difference", "sd"])
        for key, values in sorted(groups.items()):
            if set(values) != set(seeds):
                raise ValueError("Incomplete seed coverage.")
            samples = list(values.values())
            writer.writerow(
                [*key, len(samples), statistics.mean(samples), statistics.stdev(samples)]
            )
            n, method, horizon, metric = key
            reference = (n, "standard_gp", horizon, metric)
            if method != "standard_gp" and reference in groups:
                baseline = groups[reference]
                diffs = [value - baseline[seed] for seed, value in values.items()]
                paired.writerow(
                    [
                        *key,
                        "standard_gp",
                        len(diffs),
                        statistics.mean(diffs),
                        statistics.stdev(diffs),
                    ]
                )
    print(f"Verified {len(rows)} physical temporal benchmark records")
    for name in ("summary.csv", "paired.csv", "raw.jsonl"):
        print(f"BEGIN {name}")
        print((output / name).read_text(encoding="utf-8"), end="")
        print(f"END {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--budgets", default="8,16")
    parser.add_argument("--maxiter", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    budgets = list(map(int, args.budgets.split(",")))
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        parser.error("Require at least two distinct seeds.")
    if min(budgets) < 4 or len(set(budgets)) != len(budgets) or args.maxiter < 1:
        parser.error("Require distinct budgets >=4 and positive fit iterations.")
    rows = []
    for seed, n in itertools.product(seeds, budgets):
        rows.extend(run_rows(seed, n, args.maxiter))
    write_results(rows, args.output, seeds, budgets)


if __name__ == "__main__":
    main()
