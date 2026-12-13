"""Paired equal-cost synthetic multi-fidelity prediction and recommendation pilot."""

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
from gpytorch.kernels import RBFKernel, ScaleKernel

from robotorchan.models import SingleTaskGP, SingleTaskMultiFidelityGP
from robotorchan.physics import (
    NonlinearFidelityPredictor,
    PhysicalParameter,
    PhysicsMean,
    autoregressive_fidelity_kernel,
)

SCENARIOS = ("linear", "nonlinear", "wrong_physics")
METHODS = ("high_only", "native", "physics", "ar", "input_ar", "nonlinear")
METRICS = (
    "rmse",
    "coverage95",
    "width95",
    "moment_nlpd",
    "recommendation_regret",
    "fit_seconds",
    "prediction_seconds",
)


def low_truth(x):
    return torch.sin(5 * x) + 0.3 * x


def truth(x, scenario):
    low = low_truth(x)
    if scenario == "nonlinear":
        return low.square() + 0.2 * x
    return 0.8 * low + 0.2 * torch.cos(8 * x)


def physics(u, scenario):
    x, s = u[..., 0], u[..., 1]
    if scenario == "wrong_physics":
        high = -0.8 * low_truth(x)
    elif scenario == "nonlinear":
        high = low_truth(x).square()
    else:
        high = 0.8 * low_truth(x)
    return (1 - s) * low_truth(x) + s * high


def fit(model, maxiter):
    model.fit(optimizer_kwargs={"options": {"maxiter": maxiter}})
    model.eval()
    return model


def run(seed, n, maxiter, draws):
    generator = torch.Generator().manual_seed(seed)
    # Each high evaluation costs four units, each low evaluation costs one.
    # Mixed allocation: n high and 4n low, versus 2n high alone.
    high_x = torch.rand(2 * n, 1, dtype=torch.double, generator=generator)
    extra = torch.rand(3 * n, 1, dtype=torch.double, generator=generator)
    low_x = torch.cat((high_x[:n], extra))
    high_noise = 0.03 * torch.randn(2 * n, 1, dtype=high_x.dtype, generator=generator)
    low_noise = 0.03 * torch.randn(4 * n, 1, dtype=high_x.dtype, generator=generator)
    # The nested lower observations are supplied to the nonlinear upper GP.
    low_y = low_truth(low_x) + low_noise
    mixed_x = torch.cat(
        (
            torch.cat((low_x, torch.zeros_like(low_x)), dim=-1),
            torch.cat((high_x[:n], torch.ones_like(high_x[:n])), dim=-1),
        )
    )
    query = torch.linspace(0, 1, 41, dtype=high_x.dtype).unsqueeze(-1)
    target_x = torch.cat((query, torch.ones_like(query)), dim=-1)
    rows = []
    for scenario, method in itertools.product(SCENARIOS, METHODS):
        torch.manual_seed(seed + 100)
        high_y = truth(high_x, scenario) + high_noise
        mixed_y = torch.cat((low_y, high_y[:n]))
        noise = torch.full_like(mixed_y, 0.03**2)
        start = time.perf_counter()
        if method == "high_only":
            model = fit(
                SingleTaskGP(high_x, high_y, train_Yvar=torch.full_like(high_y, 0.03**2)),
                maxiter,
            )
        elif method in ("native", "physics"):
            mean = None
            if method == "physics":
                mean = PhysicsMean(lambda u, scenario=scenario: physics(u, scenario))
            model = fit(
                SingleTaskMultiFidelityGP(
                    mixed_x,
                    mixed_y,
                    train_Yvar=noise,
                    data_fidelities=[1],
                    mean_module=mean,
                    outcome_transform=None,
                ),
                maxiter,
            )
        elif method in ("ar", "input_ar"):
            scale = PhysicalParameter(0.8, trainable=True)
            transition = scale if method == "ar" else lambda u: 0.5 + u[..., 0]
            kernel = autoregressive_fidelity_kernel(
                [ScaleKernel(RBFKernel(active_dims=[0])) for _ in range(2)],
                [transition],
                fidelity_dim=1,
            )
            model = fit(
                SingleTaskGP(
                    mixed_x, mixed_y, train_Yvar=noise, covar_module=kernel, outcome_transform=None
                ),
                maxiter,
            )
        else:
            low = fit(
                SingleTaskGP(low_x, low_y, train_Yvar=torch.full_like(low_y, 0.03**2)),
                maxiter,
            )
            upper_x = torch.cat((high_x[:n], low_y[:n]), dim=-1)
            high = fit(
                SingleTaskGP(
                    upper_x, high_y[:n], train_Yvar=torch.full_like(high_y[:n], 0.03**2)
                ),
                maxiter,
            )
            model = NonlinearFidelityPredictor([low, high]).eval()
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        with torch.no_grad():
            if method == "nonlinear":
                paths = model.sample_paths(query, num_samples=draws).squeeze(-1)
                mean = paths.mean(dim=0)
                variance = paths.var(dim=0)
                lower, upper = torch.quantile(paths, paths.new_tensor([0.025, 0.975]), dim=0)
            else:
                posterior = model.posterior(query if method == "high_only" else target_x)
                mean = posterior.mean.squeeze(-1)
                variance = posterior.variance.squeeze(-1)
                radius = 1.959964 * variance.sqrt()
                lower, upper = mean - radius, mean + radius
            prediction_seconds = time.perf_counter() - start
            target = truth(query, scenario).squeeze(-1)
            error = mean - target
            variance = variance.clamp_min(1e-12)
            nlpd = 0.5 * (math.log(2 * math.pi) + variance.log() + error.square() / variance)
            rows.append(
                {
                    "seed": seed,
                    "n": n,
                    "scenario": scenario,
                    "method": method,
                    "cost": 8 * n,
                    "n_high": 2 * n if method == "high_only" else n,
                    "n_low": 0 if method == "high_only" else 4 * n,
                    "rmse": error.square().mean().sqrt().item(),
                    "coverage95": ((target >= lower) & (target <= upper)).double().mean().item(),
                    "width95": (upper - lower).mean().item(),
                    "moment_nlpd": nlpd.mean().item(),
                    "recommendation_regret": (target.max() - target[mean.argmax()]).item(),
                    "fit_seconds": fit_seconds,
                    "prediction_seconds": prediction_seconds,
                }
            )
    return rows


def write_results(rows, output, seeds, budgets):
    keys = ("seed", "n", "scenario", "method")
    expected = set(itertools.product(seeds, budgets, SCENARIOS, METHODS))
    actual = {tuple(row[k] for k in keys) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Missing or duplicate multi-fidelity records.")
    groups = defaultdict(dict)
    for row in rows:
        if row["cost"] != 4 * row["n_high"] + row["n_low"] or row["cost"] != 8 * row["n"]:
            raise ValueError("Unequal evaluation costs.")
        for metric in METRICS:
            value = row[metric]
            if not math.isfinite(value) or (metric != "moment_nlpd" and value < 0):
                raise ValueError("Invalid metric.")
            if metric == "coverage95" and value > 1:
                raise ValueError("Invalid coverage.")
            groups[(*tuple(row[k] for k in keys[1:]), metric)][row["seed"]] = value
    output.mkdir(parents=True, exist_ok=True)
    (output / "raw.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    with (
        (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream,
        (output / "paired.csv").open("w", newline="", encoding="utf-8") as paired_stream,
    ):
        writer, paired = csv.writer(stream), csv.writer(paired_stream)
        columns = [*keys[1:], "metric"]
        writer.writerow([*columns, "n_seeds", "mean", "sd"])
        paired.writerow([*columns, "reference_method", "n_pairs", "mean_difference", "sd"])
        for key, values in sorted(groups.items()):
            samples = list(values.values())
            writer.writerow(
                [*key, len(samples), statistics.mean(samples), statistics.stdev(samples)]
            )
            n, scenario, method, metric = key
            if method != "high_only":
                baseline = groups[n, scenario, "high_only", metric]
                diffs = [value - baseline[seed] for seed, value in values.items()]
                paired.writerow(
                    [
                        *key,
                        "high_only",
                        len(diffs),
                        statistics.mean(diffs),
                        statistics.stdev(diffs),
                    ]
                )
    print(f"Verified {len(rows)} multifidelity records")
    for name in ("summary.csv", "paired.csv", "raw.jsonl"):
        print(f"BEGIN {name}")
        print((output / name).read_text(encoding="utf-8"), end="")
        print(f"END {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--budgets", default="3,6")
    parser.add_argument("--maxiter", type=int, default=20)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    budgets = list(map(int, args.budgets.split(",")))
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        parser.error("Require distinct seeds, at least two.")
    if min(budgets) < 3 or len(set(budgets)) != len(budgets):
        parser.error("Require distinct budgets >=3.")
    if args.maxiter < 1 or args.draws < 2:
        parser.error("Require positive fit iterations and at least two draws.")
    rows = []
    for seed, n in itertools.product(seeds, budgets):
        rows.extend(run(seed, n, args.maxiter, args.draws))
    write_results(rows, args.output, seeds, budgets)


if __name__ == "__main__":
    main()
