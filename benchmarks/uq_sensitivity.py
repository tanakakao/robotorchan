"""Reproducible Ishigami sensitivity benchmark; optional SALib reference."""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
from torch.distributions import Uniform

from robotorchan.sensitivity import sobol_indices
from robotorchan.uq import propagate_uncertainty, quadrature_propagate


def ishigami(x):
    return x[..., 0].sin() + 7 * x[..., 1].sin().square() + 0.1 * x[..., 2] ** 4 * x[..., 0].sin()


def run(sizes, seeds, compare_salib=False):
    low = torch.tensor(-math.pi, dtype=torch.double)
    laws = [Uniform(low, -low) for _ in range(3)]
    first = low.new_tensor([0.313905, 0.442411, 0.0])
    total = low.new_tensor([0.557589, 0.442411, 0.243684])
    rows = []
    if compare_salib:
        from SALib.analyze import sobol as analyze
        from SALib.sample import sobol as sample

        problem = {
            "num_vars": 3,
            "names": ["x1", "x2", "x3"],
            "bounds": [[-math.pi, math.pi]] * 3,
        }
    for n in sizes:
        for seed in seeds:
            for method in ("mc", "qmc"):
                start = time.perf_counter()
                result = sobol_indices(ishigami, laws, n, method=method, seed=seed)
                rows.append(
                    {
                        "method": method,
                        "n": n,
                        "seed": seed,
                        "evaluations": result.n_evaluations,
                        "first_mae": float((result.first_order - first).abs().mean()),
                        "total_mae": float((result.total_order - total).abs().mean()),
                        "seconds": time.perf_counter() - start,
                    }
                )
            if compare_salib:
                start = time.perf_counter()
                x = sample.sample(problem, n, calc_second_order=False, seed=seed)
                y = ishigami(torch.from_numpy(x)).numpy()
                result = analyze.analyze(
                    problem, y, calc_second_order=False, seed=seed, print_to_console=False
                )
                rows.append(
                    {
                        "method": "salib",
                        "n": n,
                        "seed": seed,
                        "evaluations": len(x),
                        "first_mae": float((torch.from_numpy(result["S1"]) - first).abs().mean()),
                        "total_mae": float((torch.from_numpy(result["ST"]) - total).abs().mean()),
                        "seconds": time.perf_counter() - start,
                    }
                )
    return rows


def propagation_rows(sizes, seeds):
    low = torch.tensor(0.0, dtype=torch.double)
    laws = [Uniform(low, low + 1), Uniform(low, low + 1)]

    def response(x):
        return x[:, 0].square() + x[:, 1]

    rows = []
    for n in sizes:
        for seed in seeds:
            for method in ("mc", "qmc"):
                start = time.perf_counter()
                result = propagate_uncertainty(response, laws, n, method=method, seed=seed)
                rows.append(
                    {
                        "method": method,
                        "evaluations": n,
                        "seed": seed,
                        "mean_error": abs(float(result.mean) - 5 / 6),
                        "variance_error": abs(float(result.variance) - (4 / 45 + 1 / 12)),
                        "seconds": time.perf_counter() - start,
                    }
                )
    for order in (2, 3, 4, 8):
        start = time.perf_counter()
        result = quadrature_propagate(response, laws, order=order)
        rows.append(
            {
                "method": "quadrature",
                "evaluations": order**2,
                "mean_error": abs(float(result.mean) - 5 / 6),
                "variance_error": abs(float(result.variance) - (4 / 45 + 1 / 12)),
                "seconds": time.perf_counter() - start,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salib", action="store_true")
    parser.add_argument("--sizes", nargs="+", type=int, default=[256, 1024, 4096])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47])
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "sensitivity": run(args.sizes, args.seeds, args.salib),
                "propagation": propagation_rows(args.sizes, args.seeds),
                "torch_version": torch.__version__,
            },
            indent=2,
        )
    )
