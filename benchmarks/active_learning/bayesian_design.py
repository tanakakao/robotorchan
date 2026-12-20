"""Reproducible analytic-reference pilot for Bayesian experimental design."""

import argparse
import json
import time

import torch
from torch.distributions import Independent, Normal

from robotorchan.acquisition import (
    create_acquisition,
    qGaussianParameterInformationGain,
)


def likelihood(X, theta):
    loc = X[..., 0].unsqueeze(-2) * theta[:, :1]
    return Independent(Normal(loc, torch.ones_like(loc)), 1)


def sample(dist, base):
    return dist.base_dist.loc + base


def run(seed, n):
    rng = torch.Generator().manual_seed(seed)
    outer, contrast, noise = [
        torch.randn(n, 1, generator=rng, dtype=torch.double) for _ in range(3)
    ]
    grid = torch.linspace(0, 2, 21, dtype=torch.double).reshape(-1, 1, 1)
    exact = qGaussianParameterInformationGain(
        torch.eye(1, dtype=torch.double),
        lambda X: X,
        lambda X: X.new_ones(1, 1),
    )(grid)
    for method in ("nmc", "pce"):
        acq = create_acquisition(
            "qBayesianInformationGain",
            likelihood,
            sample,
            outer,
            contrast,
            noise,
            estimator=method,
        )
        start = time.perf_counter()
        with torch.no_grad():
            scores = acq(grid)
        elapsed = time.perf_counter() - start
        index = scores.argmax()
        yield {
            "seed": seed,
            "samples": n,
            "method": method,
            "rmse_nats": (scores - exact).square().mean().sqrt().item(),
            "selected_design": grid[index].item(),
            "reference_regret_nats": (exact.max() - exact[index]).item(),
            "evaluation_seconds": elapsed,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--samples", default="64,256")
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for n in map(int, args.samples.split(",")):
            if n < 2:
                raise ValueError("At least two samples are required.")
            for row in run(seed, n):
                print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
