"""Physical temporal dynamics pilot with analytic trajectory references."""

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

from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicsMean, physical_rate_forecast, physical_trajectory_forecast

RATE_METHODS = ("standard_rate_gp", "physics_rate_gp", "physics_only")
UNCERTAINTY_METHODS = ("paired", "independent", "plug_in")


def rate_rows(seed, steps, draws):
    generator = torch.Generator().manual_seed(seed)
    state = 0.2 + 1.3 * torch.rand(16, 1, generator=generator, dtype=torch.double)
    t = torch.rand(16, 1, generator=generator, dtype=state.dtype)
    x = torch.cat((state, t), dim=-1)
    y = -0.8 * state + 0.02 * torch.randn(state.shape, dtype=state.dtype, generator=generator)
    times = torch.linspace(0, 2, steps + 1, dtype=state.dtype)
    target = torch.exp(-0.8 * times)
    rows = []
    for method in RATE_METHODS:
        torch.manual_seed(seed + 100)
        start = time.perf_counter()
        model = None
        if method != "physics_only":
            mean = None
            if method == "physics_rate_gp":
                mean = PhysicsMean(lambda z: -0.6 * z[..., 0])
            kernel = ScaleKernel(RBFKernel(ard_num_dims=2)).to(x)
            kernel.base_kernel.lengthscale = 0.7
            kernel.outputscale = 0.1
            model = SingleTaskGP(
                x,
                y,
                train_Yvar=torch.full_like(y, 0.02**2),
                mean_module=mean,
                covar_module=kernel,
                outcome_transform=None,
            )
            model.eval()
        setup_seconds = time.perf_counter() - start
        start = time.perf_counter()
        with torch.no_grad():
            if model is None:
                prediction = torch.exp(-0.6 * times)
                samples = None
            else:
                forecast = physical_rate_forecast(
                    model, times.new_ones(1), times, num_samples=draws
                )
                prediction = forecast.mean[:, 0]
                samples = forecast.samples[:, :, 0]
        elapsed = time.perf_counter() - start
        # Compare both resolutions at the same physical evaluation times.
        indices = torch.arange(steps // 4, steps + 1, steps // 4)
        error = prediction[indices] - target[indices]
        row = {
            "kind": "rate",
            "seed": seed,
            "steps": steps,
            "method": method,
            "rmse": error.square().mean().sqrt().item(),
            "terminal_error": error[-1].abs().item(),
            "setup_seconds": setup_seconds,
            "prediction_seconds": elapsed,
        }
        if samples is not None:
            interval = torch.quantile(samples[:, indices], times.new_tensor([0.025, 0.975]), dim=0)
            row["coverage95"] = (
                ((target[indices] >= interval[0]) & (target[indices] <= interval[1]))
                .double()
                .mean()
                .item()
            )
            row["width95"] = (interval[1] - interval[0]).mean().item()
        rows.append(row)
    return rows


def uncertainty_rows(seed, draws):
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(draws, 2, dtype=torch.double, generator=generator)
    times = torch.linspace(0, 2, 9, dtype=noise.dtype)
    initial = 1 + 0.2 * noise[:, :1]
    theta = 0.5 - 0.12 * noise[:, :1] + 0.16 * noise[:, 1:]
    # x(t)=x0+theta*t; Var(x0)=Var(theta)=0.04, Cov=-0.024.
    reference_mean = 1 + 0.5 * times
    reference_var = 0.04 + 0.04 * times.square() - 0.048 * times
    permutation = torch.randperm(draws, generator=generator)
    rows = []
    for method in UNCERTAINTY_METHODS:
        start = time.perf_counter()
        x0, coefficients = initial, theta
        if method == "independent":
            coefficients = theta[permutation]
        elif method == "plug_in":
            x0, coefficients = initial.mean(0, keepdim=True), theta.mean(0, keepdim=True)
        result = physical_trajectory_forecast(lambda t, x, p: p, times, x0, coefficients)
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "kind": "uncertainty",
                "seed": seed,
                "steps": 8,
                "method": method,
                "mean_rmse": (result.mean[:, 0] - reference_mean).square().mean().sqrt().item(),
                "variance_rmse": (
                    (result.variance[:, 0] - reference_var).square().mean().sqrt().item()
                ),
                "terminal_variance": result.variance[-1, 0].item(),
                "prediction_seconds": elapsed,
            }
        )
    return rows


def write_results(rows, output, seeds):
    expected = {
        ("rate", seed, steps, method)
        for seed, steps, method in itertools.product(seeds, (8, 16), RATE_METHODS)
    }
    expected.update(
        ("uncertainty", seed, 8, method)
        for seed, method in itertools.product(seeds, UNCERTAINTY_METHODS)
    )
    keys = ("kind", "seed", "steps", "method")
    if {tuple(row[k] for k in keys) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate dynamics benchmark records.")
    groups = defaultdict(dict)
    for row in rows:
        for metric, value in row.items():
            if metric in keys:
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid metric: {metric}")
            if metric == "coverage95" and value > 1:
                raise ValueError("Invalid coverage.")
            groups[(row["kind"], row["steps"], row["method"], metric)][row["seed"]] = value
    output.mkdir(parents=True, exist_ok=True)
    (output / "raw.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["kind", "steps", "method", "metric", "n_seeds", "mean", "sd"])
        for key, values in sorted(groups.items()):
            if set(values) != set(seeds):
                raise ValueError("Incomplete seed coverage.")
            samples = list(values.values())
            writer.writerow(
                [*key, len(samples), statistics.mean(samples), statistics.stdev(samples)]
            )
    print(f"Verified {len(rows)} physical temporal dynamics benchmark records")
    for name in ("summary.csv", "raw.jsonl"):
        print(f"BEGIN {name}")
        print((output / name).read_text(encoding="utf-8"), end="")
        print(f"END {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or args.draws < 2:
        parser.error("Require distinct seeds and at least two draws.")
    rows = []
    for seed in seeds:
        for steps in (8, 16):
            rows.extend(rate_rows(seed, steps, args.draws))
        rows.extend(uncertainty_rows(seed, args.draws * 4))
    write_results(rows, args.output, seeds)


if __name__ == "__main__":
    main()
