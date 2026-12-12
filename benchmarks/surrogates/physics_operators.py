"""Paired scalar operator GP pilot with correct and misspecified physical knowledge."""

import argparse
import csv
import itertools
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import gpytorch
import torch
from gpytorch.kernels import ScaleKernel
from gpytorch.means import ZeroMean

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    DirectionalDerivativeRBFKernel,
    LinearOperatorKernel,
    condition_gaussian_inequalities,
    local_operator_inputs,
    repair_gaussian_covariance,
)

METHODS = ("value_n", "value_2n", "equation", "shape", "equation_shape")
SCENARIOS = ("correct", "wrong_equation", "wrong_shape")
METRICS = ("rmse", "latent_nlpd", "coverage95", "width95", "residual_rmse", "violation_rate")


def truth(x, scenario):
    if scenario == "wrong_shape":
        return x + 0.25 * torch.sin(2 * torch.pi * x)
    return x.square() + 0.2 * x


def curvature(x, scenario):
    if scenario == "wrong_shape":
        return -(torch.pi**2) * torch.sin(2 * torch.pi * x)
    return torch.full_like(x, 2.0)


def run(seed, n, maxiter):
    rng = torch.Generator().manual_seed(seed)
    x = 0.1 + 0.8 * torch.rand(2 * n, 1, generator=rng, dtype=torch.double)
    noise = 0.03 * torch.randn(2 * n, 1, generator=rng, dtype=x.dtype)
    grid = torch.linspace(0, 1, 41, dtype=x.dtype).unsqueeze(-1)
    collocation = torch.linspace(0.05, 0.95, n, dtype=x.dtype).unsqueeze(-1)
    value_rows = local_operator_inputs(grid, value=1.0)
    gradient_rows = local_operator_inputs(grid, gradient=x.new_ones(1))
    second_rows = local_operator_inputs(grid, hessian=x.new_ones(1, 1))
    sign_rows = local_operator_inputs(collocation, gradient=x.new_ones(1))
    joint = torch.cat([value_rows, gradient_rows, second_rows, sign_rows])
    rows = []
    for scenario, method in itertools.product(SCENARIOS, METHODS):
        torch.manual_seed(seed)
        y = truth(x, scenario) + noise
        count = 2 * n if method == "value_2n" else n
        train_x = local_operator_inputs(x[:count], value=1.0)
        train_y = y[:count]
        variance = torch.full_like(train_y, 0.03**2)
        if method in ("equation", "equation_shape"):
            residual = local_operator_inputs(collocation, hessian=x.new_ones(1, 1))
            target = curvature(collocation, scenario)
            if scenario == "wrong_equation":
                target = target - 3
            train_x = torch.cat([train_x, residual])
            train_y = torch.cat([train_y, target])
            variance = torch.cat([variance, torch.full_like(target, 0.15**2)])
        kernel = LinearOperatorKernel(DirectionalDerivativeRBFKernel(1), terms=3, feature_dim=4)
        start = time.perf_counter()
        model = SingleTaskGP(
            train_x,
            train_y,
            train_Yvar=variance,
            covar_module=ScaleKernel(kernel),
            mean_module=ZeroMean(),
            outcome_transform=None,
        )
        model.fit(optimizer_kwargs={"options": {"maxiter": maxiter}})
        fit_seconds = time.perf_counter() - start
        with torch.no_grad(), gpytorch.settings.fast_pred_var(False):
            posterior = model.posterior(joint)
            mean = posterior.mean.squeeze(-1)
            original = posterior.distribution.covariance_matrix
            prior_scale = model.covar_module(joint, diag=True).abs().max().item()
            psd_atol = 1e-8 * max(1.0, prior_scale)
            cov = repair_gaussian_covariance(original, atol=psd_atol)
            psd_correction = torch.linalg.matrix_norm(cov - original, ord=2).item()
            if method in ("shape", "equation_shape"):
                # Soft sign observations; the final distribution is an ADF Gaussian approximation.
                mean, cov = condition_gaussian_inequalities(
                    mean,
                    cov,
                    x.new_zeros(n),
                    indices=tuple(range(3 * len(grid), len(joint))),
                    softness=1.0,
                )
            m = len(grid)
            error = mean[:m] - truth(grid, scenario).squeeze(-1)
            var = cov.diagonal()[:m].clamp_min(1e-12)
            residual = mean[2 * m : 3 * m] - curvature(grid, scenario).squeeze(-1)
            nlpd = 0.5 * (math.log(2 * math.pi) + var.log() + error.square() / var)
            rows.append(
                {
                    "seed": seed,
                    "n": n,
                    "scenario": scenario,
                    "method": method,
                    "value_observations": count,
                    "equation_observations": n if method in ("equation", "equation_shape") else 0,
                    "sign_observations": n if method in ("shape", "equation_shape") else 0,
                    "fit_seconds": fit_seconds,
                    "psd_atol": psd_atol,
                    "psd_correction": psd_correction,
                    "rmse": error.square().mean().sqrt().item(),
                    "latent_nlpd": nlpd.mean().item(),
                    "coverage95": (error.abs() <= 1.959964 * var.sqrt()).double().mean().item(),
                    "width95": (2 * 1.959964 * var.sqrt()).mean().item(),
                    "residual_rmse": residual.square().mean().sqrt().item(),
                    "violation_rate": (mean[m : 2 * m] < 0).double().mean().item(),
                }
            )
    return rows


def write_results(rows, output, seeds, budgets):
    expected = set(itertools.product(seeds, budgets, SCENARIOS, METHODS))
    keys = ("seed", "n", "scenario", "method")
    if len(rows) != len(expected) or {tuple(r[k] for k in keys) for r in rows} != expected:
        raise ValueError("Missing or duplicate benchmark records.")
    groups = defaultdict(dict)
    for row in rows:
        for metric in (*METRICS, "fit_seconds", "psd_correction"):
            value = row[metric]
            if not math.isfinite(value) or (metric != "latent_nlpd" and value < 0):
                raise ValueError("Invalid metric.")
            if metric in ("coverage95", "violation_rate") and value > 1:
                raise ValueError("Invalid rate.")
            key = (row["n"], row["scenario"], row["method"], metric)
            groups[key][row["seed"]] = value
    output.mkdir(parents=True, exist_ok=True)
    (output / "raw.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    with (
        (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream,
        (output / "paired.csv").open("w", newline="", encoding="utf-8") as paired_stream,
    ):
        writer, paired = csv.writer(stream), csv.writer(paired_stream)
        columns = ["n", "scenario", "method", "metric"]
        writer.writerow([*columns, "n_seeds", "mean", "sd"])
        paired.writerow([*columns, "reference", "n_pairs", "mean_difference", "sd"])
        for key, values in sorted(groups.items()):
            samples = list(values.values())
            writer.writerow(
                [*key, len(samples), statistics.mean(samples), statistics.stdev(samples)]
            )
            n, scenario, method, metric = key
            if method != "value_n":
                refs = ("value_n", "value_2n") if method != "value_2n" else ("value_n",)
                for ref in refs:
                    baseline = groups[n, scenario, ref, metric]
                    diffs = [value - baseline[seed] for seed, value in values.items()]
                    paired.writerow(
                        [*key, ref, len(diffs), statistics.mean(diffs), statistics.stdev(diffs)]
                    )
    print(f"Verified {len(rows)} physics operator records")
    print("BEGIN summary.csv")
    print((output / "summary.csv").read_text(encoding="utf-8"), end="")
    print("END summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--budgets", default="4,8")
    parser.add_argument("--maxiter", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    budgets = list(map(int, args.budgets.split(",")))
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        parser.error("At least two distinct seeds are required.")
    if min(budgets) < 3 or len(set(budgets)) != len(budgets) or args.maxiter < 1:
        parser.error("Use distinct budgets >=3 and positive maxiter.")
    rows = []
    for seed, n in itertools.product(seeds, budgets):
        rows.extend(run(seed, n, args.maxiter))
    write_results(rows, args.output, seeds, budgets)


if __name__ == "__main__":
    main()
