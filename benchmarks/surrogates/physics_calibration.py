"""Paired calibration pilot with an analytic Gaussian posterior reference."""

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

from robotorchan.physics import (
    calibration_laplace,
    calibration_split_rhat,
    fit_calibration_map,
    fit_calibration_variational,
    sample_calibration_mcmc,
)

SCENARIOS = ("no_discrepancy", "gp_discrepancy")
ASSUMPTIONS = ("noise_only", "gp_discrepancy")
METHODS = ("map", "laplace", "mcmc", "vi")
METRICS = ("parameter_rmse", "reference_mean_rmse", "prediction_rmse", "fit_seconds")
DISTRIBUTION_METRICS = ("reference_covariance_error", "coverage95", "width95", "prediction_nlpd")


def design(x):
    return torch.stack((torch.ones_like(x), x), dim=-1)


def kernel(x, z):
    return 0.04 * torch.exp(-0.5 * ((x[:, None] - z[None, :]) / 0.5).square())


def run(seed, n, draws, steps):
    rng = torch.Generator().manual_seed(seed)
    x = torch.sort(0.7 * torch.rand(n, dtype=torch.double, generator=rng)).values
    test = torch.linspace(0.75, 1.0, 12, dtype=x.dtype)
    a, b = design(x), design(test)
    truth = x.new_tensor([1.0, 2.0])
    all_x = torch.cat((x, test))
    joint = kernel(all_x, all_x) + 1e-12 * torch.eye(len(all_x), dtype=x.dtype)
    residual = torch.linalg.cholesky(joint) @ torch.randn(len(all_x), dtype=x.dtype, generator=rng)
    noise = 0.05 * torch.randn(n, dtype=x.dtype, generator=rng)
    prior_precision = torch.eye(2, dtype=x.dtype)
    rows = []
    for scenario, assumption in itertools.product(SCENARIOS, ASSUMPTIONS):
        active = scenario == "gp_discrepancy"
        y = a @ truth + noise + (residual[:n] if active else 0)
        target = b @ truth + (residual[n:] if active else 0)
        cov = 0.05**2 * torch.eye(n, dtype=x.dtype)
        cross = x.new_zeros(n, len(test))
        test_cov = x.new_zeros(len(test), len(test))
        if assumption == "gp_discrepancy":
            cov = cov + kernel(x, x)
            cross = kernel(x, test)
            test_cov = kernel(test, test)
        factor = torch.linalg.cholesky(cov)
        weighted_a = torch.cholesky_solve(a, factor)
        weighted_y = torch.cholesky_solve(y[:, None], factor).squeeze(-1)
        precision = prior_precision + a.mT @ weighted_a
        reference_cov = torch.linalg.inv(precision)
        reference_mean = reference_cov @ (a.mT @ weighted_y)
        # Exact quadratic log posterior; precompute fixed covariance algebra for all methods.
        linear = a.mT @ weighted_y

        def density(theta, p=precision, h=linear):
            return h @ theta - 0.5 * theta @ p @ theta

        gain = torch.cholesky_solve(cross, factor).mT
        prediction_design = b - gain @ a
        offset = gain @ y
        conditional_cov = test_cov - gain @ cross
        for method in METHODS:
            generator = torch.Generator().manual_seed(seed + 100)
            start = time.perf_counter()
            posterior_cov = None
            rhat = None
            acceptance = None
            initial = x.new_zeros(2)
            if method in ("map", "laplace"):
                mode = fit_calibration_map(density, initial).mode
                mean = mode
                if method == "laplace":
                    posterior_cov = calibration_laplace(density, mode).covariance_matrix
            elif method == "mcmc":
                # Whiten using fixed likelihood/prior curvature for a fair, explicit proposal.
                scale = torch.linalg.cholesky(reference_cov)

                def whitened(z, transform=scale, log_density=density):
                    return log_density(transform @ z)

                starts = torch.randn(4, 2, dtype=x.dtype, generator=generator)
                result = sample_calibration_mcmc(
                    whitened,
                    starts,
                    num_samples=draws,
                    warmup=draws // 2,
                    proposal_scale=1.0,
                    generator=generator,
                )
                samples = result.samples @ scale.mT
                flat = samples.flatten(0, 1)
                mean = flat.mean(0)
                posterior_cov = torch.cov(flat.mT)
                rhat = calibration_split_rhat(samples).max().item()
                acceptance = result.acceptance_rate.mean().item()
            else:
                result = fit_calibration_variational(
                    density, initial, num_steps=steps, mc_samples=32, generator=generator
                )
                mean = result.posterior.mean
                posterior_cov = result.posterior.covariance_matrix
            elapsed = time.perf_counter() - start
            error = offset + prediction_design @ mean - target
            row = {
                "seed": seed,
                "n": n,
                "scenario": scenario,
                "assumption": assumption,
                "method": method,
                "parameter_rmse": (mean - truth).square().mean().sqrt().item(),
                "reference_mean_rmse": (mean - reference_mean).square().mean().sqrt().item(),
                "prediction_rmse": error.square().mean().sqrt().item(),
                "fit_seconds": elapsed,
                "rhat_max": rhat,
                "acceptance": acceptance,
                **dict.fromkeys(DISTRIBUTION_METRICS),
            }
            if posterior_cov is not None:
                variance = (
                    (conditional_cov + prediction_design @ posterior_cov @ prediction_design.mT)
                    .diagonal()
                    .clamp_min(1e-12)
                )
                radius = 1.959964 * variance.sqrt()
                row.update(
                    reference_covariance_error=(posterior_cov - reference_cov).norm().item(),
                    coverage95=(error.abs() <= radius).double().mean().item(),
                    width95=(2 * radius).mean().item(),
                    prediction_nlpd=(
                        0.5 * (math.log(2 * math.pi) + variance.log() + error.square() / variance)
                    )
                    .mean()
                    .item(),
                )
            rows.append(row)
    return rows


def write_results(rows, output, seeds, budgets):
    keys = ("seed", "n", "scenario", "assumption", "method")
    expected = set(itertools.product(seeds, budgets, SCENARIOS, ASSUMPTIONS, METHODS))
    if len(rows) != len(expected) or {tuple(r[k] for k in keys) for r in rows} != expected:
        raise ValueError("Missing or duplicate calibration records.")
    groups = defaultdict(dict)
    for row in rows:
        for metric in (*METRICS, *DISTRIBUTION_METRICS):
            value = row[metric]
            if metric in DISTRIBUTION_METRICS and row["method"] == "map":
                if value is not None:
                    raise ValueError("MAP must not report distribution metrics.")
                continue
            if value is None or not math.isfinite(value):
                raise ValueError("Missing or nonfinite metric.")
            if metric != "prediction_nlpd" and value < 0:
                raise ValueError("Negative metric.")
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
        paired.writerow([*columns, "reference_assumption", "n_pairs", "mean_difference", "sd"])
        for key, values in sorted(groups.items()):
            samples = list(values.values())
            writer.writerow(
                [*key, len(samples), statistics.mean(samples), statistics.stdev(samples)]
            )
            n, scenario, assumption, method, metric = key
            if assumption == "gp_discrepancy":
                baseline = groups[n, scenario, "noise_only", method, metric]
                diffs = [value - baseline[seed] for seed, value in values.items()]
                paired.writerow(
                    [
                        *key,
                        "noise_only",
                        len(diffs),
                        statistics.mean(diffs),
                        statistics.stdev(diffs),
                    ]
                )
    print(f"Verified {len(rows)} calibration records")
    print("BEGIN summary.csv")
    print((output / "summary.csv").read_text(encoding="utf-8"), end="")
    print("END summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--budgets", default="8,16")
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    budgets = list(map(int, args.budgets.split(",")))
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        parser.error("At least two distinct seeds are required.")
    if min(budgets) < 3 or len(set(budgets)) != len(budgets):
        parser.error("Use distinct budgets >=3.")
    if args.draws < 4 or args.steps < 1:
        parser.error("Use at least four draws and a positive step count.")
    rows = []
    for seed, n in itertools.product(seeds, budgets):
        rows.extend(run(seed, n, args.draws, args.steps))
    write_results(rows, args.output, seeds, budgets)


if __name__ == "__main__":
    main()
