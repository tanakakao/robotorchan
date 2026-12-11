"""Paired value and derivative GP pilot with equal-row controls and noisy sensitivities."""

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
from gpytorch.means import ZeroMean

from robotorchan.models import SingleTaskGP, SingleTaskVariationalGP
from robotorchan.physics import (
    DifferentialPhysicsMean,
    DirectionalDerivativeRBFKernel,
    differential_inputs,
)

METHODS = ("value_n", "value_2n", "value_3n", "first", "second", "physics", "svgp")
SCENARIOS = ("accurate", "noisy", "biased")
REGIONS = ("interpolation", "extrapolation")
METRICS = ("rmse", "mae", "latent_nlpd", "coverage95", "width95", "fit_seconds")


def truth(x, order=0):
    if order == 0:
        return x + 0.2 * torch.sin(6 * x)
    if order == 1:
        return 1 + 1.2 * torch.cos(6 * x)
    return -7.2 * torch.sin(6 * x)


def run(seed, n, maxiter, epochs):
    rng = torch.Generator().manual_seed(seed)
    x = 0.1 + 0.6 * torch.rand(3 * n, 1, generator=rng, dtype=torch.double)
    eps = torch.randn(3 * n, 1, generator=rng, dtype=x.dtype)
    values = truth(x) + 0.03 * eps
    z = x[:n]
    direction = x.new_ones(1)
    rows = []
    for scenario, method in itertools.product(SCENARIOS, METHODS):
        torch.manual_seed(seed)
        first_sd, second_sd = (0.05, 0.3) if scenario != "noisy" else (0.5, 3.0)
        bias = 0.5 if scenario == "biased" else 0.0
        if method.startswith("value"):
            count = {"value_n": n, "value_2n": 2 * n, "value_3n": 3 * n}[method]
            train_x, train_y = x[:count], values[:count]
            noise = torch.full_like(train_y, 0.03**2)
            kernel = RBFKernel()
            mean = ZeroMean()
        else:
            parts = [differential_inputs(z, 0), differential_inputs(z, 1, direction)]
            targets = [values[:n], truth(z, 1) + first_sd * eps[n : 2 * n] + bias]
            variances = [torch.full_like(z, 0.03**2), torch.full_like(z, first_sd**2)]
            if method in ("second", "physics", "svgp"):
                parts.append(differential_inputs(z, 2, direction))
                targets.append(truth(z, 2) + second_sd * eps[2 * n :] + bias)
                variances.append(torch.full_like(z, second_sd**2))
            train_x, train_y, noise = map(torch.cat, (parts, targets, variances))
            kernel = DirectionalDerivativeRBFKernel(1)
            if method == "physics":
                mean = DifferentialPhysicsMean(
                    lambda u: u[..., 0], spatial_dim=1, directional=True
                )
            else:
                mean = ZeroMean()
        start = time.perf_counter()
        if method == "svgp":
            inducing = differential_inputs(torch.linspace(0.1, 0.7, n, dtype=x.dtype)[:, None], 0)
            model = SingleTaskVariationalGP(
                train_x,
                train_y,
                covar_module=ScaleKernel(kernel),
                mean_module=mean,
                inducing_points=inducing,
                learn_inducing_points=False,
                outcome_transform=None,
            )
            model.fit(epochs=epochs, batch_size=n)
        else:
            model = SingleTaskGP(
                train_x,
                train_y,
                train_Yvar=noise,
                covar_module=ScaleKernel(kernel),
                mean_module=mean,
                outcome_transform=None,
            )
            model.fit(optimizer_kwargs={"options": {"maxiter": maxiter}})
        elapsed = time.perf_counter() - start
        for region, limits in zip(REGIONS, ((0.1, 0.7), (0.71, 1.0)), strict=True):
            query = torch.linspace(*limits, 80, dtype=x.dtype).unsqueeze(-1)
            encoded = query if method.startswith("value") else differential_inputs(query, 0)
            with torch.no_grad():
                posterior = model.posterior(encoded)
                error = truth(query) - posterior.mean
                variance = posterior.variance.clamp_min(1e-12)
                std = variance.sqrt()
                nlpd = 0.5 * (math.log(2 * math.pi) + variance.log() + error.square() / variance)
            rows.append(
                {
                    "seed": seed,
                    "n": n,
                    "scenario": scenario,
                    "method": method,
                    "region": region,
                    "observations": len(train_x),
                    "first_noise_std": first_sd,
                    "second_noise_std": second_sd,
                    "derivative_bias": bias,
                    "maxiter": maxiter,
                    "epochs": epochs,
                    "rmse": error.square().mean().sqrt().item(),
                    "mae": error.abs().mean().item(),
                    "latent_nlpd": nlpd.mean().item(),
                    "coverage95": (error.abs() <= 1.959964 * std).double().mean().item(),
                    "width95": (2 * 1.959964 * std).mean().item(),
                    "fit_seconds": elapsed,
                }
            )
    return rows


def write_results(rows, output, seeds, budgets):
    expected = set(itertools.product(seeds, budgets, SCENARIOS, METHODS, REGIONS))
    keys = ("seed", "n", "scenario", "method", "region")
    if len(rows) != len(expected) or {tuple(r[k] for k in keys) for r in rows} != expected:
        raise ValueError("Missing or duplicate benchmark records.")
    groups = defaultdict(dict)
    for row in rows:
        for metric in METRICS:
            value = row[metric]
            if not math.isfinite(value) or (metric != "latent_nlpd" and value < 0):
                raise ValueError("Invalid benchmark metric.")
            if metric == "coverage95" and value > 1:
                raise ValueError("Invalid coverage.")
            key = (row["n"], row["scenario"], row["method"], row["region"], metric)
            groups[key][row["seed"]] = value
    output.mkdir(parents=True, exist_ok=True)
    (output / "raw.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    with (
        (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream,
        (output / "paired.csv").open("w", newline="", encoding="utf-8") as paired_stream,
    ):
        writer = csv.writer(stream)
        paired = csv.writer(paired_stream)
        columns = ["n", "scenario", "method", "region", "metric"]
        writer.writerow([*columns, "n_seeds", "mean", "sd"])
        paired.writerow([*columns, "reference", "n_pairs", "mean_difference", "sd"])
        for key, values in sorted(groups.items()):
            samples = list(values.values())
            writer.writerow(
                [*key, len(samples), statistics.mean(samples), statistics.stdev(samples)]
            )
            n, scenario, method, region, metric = key
            refs = {
                "value_2n": ("value_n",),
                "value_3n": ("value_n",),
                "first": ("value_n", "value_2n"),
                "second": ("value_n", "value_3n", "first"),
                "physics": ("second", "value_3n"),
                "svgp": ("second", "value_3n"),
            }
            for ref in refs.get(method, ()):
                baseline = groups[n, scenario, ref, region, metric]
                diffs = [value - baseline[seed] for seed, value in values.items()]
                paired.writerow(
                    [*key, ref, len(diffs), statistics.mean(diffs), statistics.stdev(diffs)]
                )
    print(f"Verified {len(rows)} physics derivative records")
    # Keep logs compact; complete raw and paired results are saved in the artifact.
    print("BEGIN summary.csv")
    print((output / "summary.csv").read_text(encoding="utf-8"), end="")
    print("END summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--budgets", default="4,8")
    parser.add_argument("--maxiter", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    budgets = list(map(int, args.budgets.split(",")))
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        parser.error("At least two distinct seeds are required.")
    if min(budgets) < 3 or len(set(budgets)) != len(budgets):
        parser.error("Use distinct budgets >=3.")
    if min(args.maxiter, args.epochs) < 1:
        parser.error("Use positive training iteration counts.")
    rows = []
    for seed, n in itertools.product(seeds, budgets):
        rows.extend(run(seed, n, args.maxiter, args.epochs))
    write_results(rows, args.output, seeds, budgets)


if __name__ == "__main__":
    main()
