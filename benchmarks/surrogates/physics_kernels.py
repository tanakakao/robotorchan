"""Paired reflection-symmetry benchmark, including misspecified physics."""

import argparse
import csv
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from gpytorch.kernels import RBFKernel, ScaleKernel
from torch import Tensor

from robotorchan.models import SingleTaskGP
from robotorchan.physics import FiniteGroupInvariantKernel

SCENARIOS = ("symmetric", "asymmetric")
METHODS = ("gp", "invariant")
REGIONS = ("observed_side", "reflected_side")
METRICS = ("rmse", "mae", "latent_nlpd", "coverage95", "width95", "symmetry_rmse")


def truth(x: Tensor, scenario: str) -> Tensor:
    u = x[..., 0]
    result = torch.cos(4 * u) + 0.5 * u.square()
    return result if scenario == "symmetric" else result + 0.7 * u


def run(seed: int, n: int, maxiter: int) -> list[dict]:
    generator = torch.Generator().manual_seed(seed)
    x = 0.1 + 0.8 * torch.rand(n, 1, generator=generator, dtype=torch.double)
    eps = 0.03 * torch.randn(n, generator=generator, dtype=x.dtype)
    positive = torch.linspace(0.1, 0.9, 80, dtype=x.dtype).unsqueeze(-1)
    rows = []
    for scenario, method in itertools.product(SCENARIOS, METHODS):
        y = (truth(x, scenario) + eps).unsqueeze(-1)
        torch.manual_seed(seed)
        base = RBFKernel()
        kernel = base
        if method == "invariant":
            kernel = FiniteGroupInvariantKernel(base, x.new_tensor([[[1]], [[-1]]]))
        model = SingleTaskGP(
            x,
            y,
            train_Yvar=torch.full_like(y, 0.03**2),
            covar_module=ScaleKernel(kernel),
            outcome_transform=None,
        )
        model.fit(optimizer_kwargs={"options": {"maxiter": maxiter}})
        with torch.no_grad():
            pos = model.posterior(positive)
            neg = model.posterior(-positive)
            symmetry = (pos.mean - neg.mean).square().mean().sqrt().item()
            for region, query, posterior in (
                ("observed_side", positive, pos),
                ("reflected_side", -positive, neg),
            ):
                error = truth(query, scenario) - posterior.mean.squeeze(-1)
                variance = posterior.variance.squeeze(-1).clamp_min(1e-12)
                std = variance.sqrt()
                nlpd = 0.5 * (math.log(2 * math.pi) + variance.log() + error.square() / variance)
                rows.append(
                    {
                        "seed": seed,
                        "n": n,
                        "maxiter": maxiter,
                        "noise_std": 0.03,
                        "scenario": scenario,
                        "method": method,
                        "region": region,
                        "rmse": error.square().mean().sqrt().item(),
                        "mae": error.abs().mean().item(),
                        "latent_nlpd": nlpd.mean().item(),
                        "coverage95": (error.abs() <= 1.959964 * std).double().mean().item(),
                        "width95": (2 * 1.959964 * std).mean().item(),
                        "symmetry_rmse": symmetry,
                    }
                )
    return rows


def write_results(rows: list[dict], output: Path, seeds: list[int], budgets: list[int]) -> None:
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
            if row["method"] == "invariant" and metric == "symmetry_rmse" and value > 1e-8:
                raise ValueError("Invariant prediction violated reflection symmetry.")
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
            mean, sd = statistics.mean(samples), statistics.stdev(samples)
            writer.writerow([*key, len(samples), mean, sd])
            n, scenario, method, region, metric = key
            if method != "gp":
                reference = groups[n, scenario, "gp", region, metric]
                diffs = [value - reference[seed] for seed, value in values.items()]
                mean, sd = statistics.mean(diffs), statistics.stdev(diffs)
                paired.writerow([*key, "gp", len(diffs), mean, sd])
    print(f"Verified {len(rows)} physics kernel records")
    for name in ("raw.jsonl", "summary.csv", "paired.csv"):
        print(f"BEGIN {name}")
        print((output / name).read_text(encoding="utf-8"), end="")
        print(f"END {name}")


def main() -> None:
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
