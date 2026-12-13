"""Paired synthetic symbolic discovery, extrapolation and trajectory pilot."""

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
from robotorchan.physics import (
    EquationLibrary,
    PhysicsMean,
    fit_sparse_equations,
    fit_trajectory_equations,
    validate_equations,
)

SCENARIOS = ("correct", "missing_term", "noisy_discovery")
METHODS = ("standard_gp", "symbolic", "residual_gp", "refined_gp")


def truth(x):
    return 0.5 * x - x.square() + 0.2 * torch.sin(6 * x)


def static_rows(seed, n, maxiter):
    generator = torch.Generator().manual_seed(seed)
    discovery_x = torch.rand(32, 1, dtype=torch.double, generator=generator) * 0.6
    discovery_noise = torch.randn(32, 1, dtype=torch.double, generator=generator)
    train_x = torch.rand(n, 1, dtype=torch.double, generator=generator) * 0.8
    train_y = truth(train_x) + 0.03 * torch.randn(n, 1, dtype=torch.double, generator=generator)
    query = torch.linspace(0, 1, 81, dtype=torch.double).unsqueeze(-1)
    target = truth(query).squeeze(-1)
    rows = []
    for scenario in SCENARIOS:
        expressions = ["1", "x", "x**2", "sin(6*x)"]
        if scenario == "missing_term":
            expressions.remove("sin(6*x)")
        library = EquationLibrary(["x"], expressions)
        noise = 0.03 if scenario == "noisy_discovery" else 0.0
        start = time.perf_counter()
        result = fit_sparse_equations(
            library,
            discovery_x,
            truth(discovery_x) + noise * discovery_noise,
            threshold=0.015,
            ridge=1e-6,
        )
        discovery_seconds = time.perf_counter() - start
        selected = {
            term for term, active in zip(expressions, result.support[:, 0], strict=True) if active
        }
        true_terms = {"x", "x**2", "sin(6*x)"}
        coefficient_map = dict(zip(expressions, result.coefficients[:, 0].tolist(), strict=True))
        coefficient_error = math.sqrt(
            sum(
                (coefficient_map.get(term, 0.0) - value) ** 2
                for term, value in (("1", 0.0), ("x", 0.5), ("x**2", -1.0), ("sin(6*x)", 0.2))
            )
        )
        for method in METHODS:
            torch.manual_seed(seed + 100)
            start = time.perf_counter()
            if method == "symbolic":
                model = result.to_law()
            else:
                mean = None
                if method != "standard_gp":
                    mean = PhysicsMean(result.to_law(trainable=method == "refined_gp"))
                model = SingleTaskGP(
                    train_x,
                    train_y,
                    train_Yvar=torch.full_like(train_y, 0.03**2),
                    mean_module=mean,
                    outcome_transform=None,
                )
                model.fit(optimizer_kwargs={"options": {"maxiter": maxiter}})
                model.eval()
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            with torch.no_grad():
                if method == "symbolic":
                    mean = model(query)
                    nlpd = 0.5 * (
                        math.log(2 * math.pi) + variance.log() + error.square() / variance
                    )
                    uncertainty = {}
                else:
                    posterior = model.posterior(query)
                    mean = posterior.mean.squeeze(-1)
                    variance = posterior.variance.squeeze(-1).clamp_min(1e-12)
                    radius = 1.959964 * variance.sqrt()
                    error = mean - target
                    uncertainty = {
                        "coverage95": (error.abs() <= radius).double().mean().item(),
                        "width95": (2 * radius).mean().item(),
                        "nlpd": nlpd.mean().item(),
                    }
                prediction_seconds = time.perf_counter() - start
                error = mean - target
                extrapolation_error = error[query[:, 0] > 0.8]
                rows.append(
                    {
                        "kind": "static",
                        "seed": seed,
                        "n": n,
                        "scenario": scenario,
                        "method": method,
                        "n_discovery": 0 if method == "standard_gp" else 32,
                        "n_target": 0 if method == "symbolic" else n,
                        "rmse": error.square().mean().sqrt().item(),
                        "extrapolation_rmse": extrapolation_error.square().mean().sqrt().item(),
                        "recommendation_regret": (target.max() - target[mean.argmax()]).item(),
                        "fit_seconds": fit_seconds,
                        "prediction_seconds": prediction_seconds,
                        **uncertainty,
                        **(
                            {}
                            if method == "standard_gp"
                            else {
                                "support_exact": float(selected == true_terms),
                                "coefficient_error": coefficient_error,
                                "discovery_seconds": discovery_seconds,
                            }
                        ),
                    }
                )
    return rows


def trajectory_rows(seed, n):
    generator = torch.Generator().manual_seed(seed)
    times = torch.linspace(0, 3, n, dtype=torch.double)

    def trajectory(t, phase, amplitude):
        return amplitude * torch.stack(((t + phase).cos(), -(t + phase).sin()), dim=-1)

    clean = [trajectory(times, phase, 1.0) for phase in (0.0, 1.0)]
    noisy = [x + 0.002 * torch.randn(x.shape, dtype=x.dtype, generator=generator) for x in clean]
    test_t = torch.linspace(0, 4, 81, dtype=torch.double)
    test_x = trajectory(test_t, 0.4, 1.5)
    test_rates = torch.stack((test_x[:, 1], -test_x[:, 0]), dim=-1)
    rows = []
    for scenario in ("observed_derivatives", "finite_difference", "noisy_difference"):
        library = EquationLibrary(["x", "v"], ["1", "x", "v", "x*v"])
        derivatives = None
        if scenario == "observed_derivatives":
            derivatives = [torch.stack((x[:, 1], -x[:, 0]), dim=-1) for x in clean]
        states = noisy if scenario == "noisy_difference" else clean
        start = time.perf_counter()
        result = fit_trajectory_equations(
            library,
            [(times, x) for x in states],
            derivatives=derivatives,
            threshold=0.05,
        )
        fit_seconds = time.perf_counter() - start
        expected = times.new_tensor([[0, 0], [0, -1], [1, 0], [0, 0]])
        start = time.perf_counter()
        score = validate_equations(
            library, result, [(test_t, test_x)], derivatives=[test_rates], max_step=0.02
        )
        rows.append(
            {
                "kind": "trajectory",
                "seed": seed,
                "n": n,
                "scenario": scenario,
                "method": "stlsq",
                "support_exact": float(torch.equal(result.support, expected != 0)),
                "coefficient_error": (result.coefficients - expected).norm().item(),
                "derivative_rmse": score.derivative_rmse.square().mean().sqrt().item(),
                "trajectory_rmse": score.trajectory_rmse.square().mean().sqrt().item(),
                "fit_seconds": fit_seconds,
                "prediction_seconds": time.perf_counter() - start,
            }
        )
    return rows


def write_results(rows, output, seeds, budgets):
    expected = {
        ("static", seed, n, scenario, method)
        for seed, n, scenario, method in itertools.product(seeds, budgets, SCENARIOS, METHODS)
    }
    expected.update(
        ("trajectory", seed, n, scenario, "stlsq")
        for seed, n, scenario in itertools.product(
            seeds, budgets, ("observed_derivatives", "finite_difference", "noisy_difference")
        )
    )
    keys = ("kind", "seed", "n", "scenario", "method")
    actual = {tuple(row[k] for k in keys) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate symbolic benchmark records.")
    groups = defaultdict(dict)
    for row in rows:
        for metric, value in row.items():
            if metric in keys or metric.startswith("n_"):
                continue
            if not math.isfinite(value) or (metric != "nlpd" and value < 0):
                raise ValueError(f"Invalid metric: {metric}")
            if metric in ("coverage95", "support_exact") and value > 1:
                raise ValueError(f"Invalid fraction: {metric}")
            key = (row["kind"], row["n"], row["scenario"], row["method"], metric)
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
        columns = ["kind", "n", "scenario", "method", "metric"]
        writer.writerow([*columns, "n_seeds", "mean", "sd"])
        paired.writerow([*columns, "reference_method", "n_pairs", "mean_difference", "sd"])
        for key, values in sorted(groups.items()):
            if set(values) != set(seeds):
                raise ValueError("Incomplete metric seed coverage.")
            samples = list(values.values())
            writer.writerow(
                [*key, len(samples), statistics.mean(samples), statistics.stdev(samples)]
            )
            kind, n, scenario, method, metric = key
            reference = (kind, n, scenario, "standard_gp", metric)
            if kind == "static" and method != "standard_gp" and reference in groups:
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
    print(f"Verified {len(rows)} symbolic benchmark records")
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
        rows.extend(static_rows(seed, n, args.maxiter))
        rows.extend(trajectory_rows(seed, n))
    write_results(rows, args.output, seeds, budgets)


if __name__ == "__main__":
    main()
