"""Reproducible analytic-reference pilot for Bayesian experimental design."""

import argparse
import json
import time

import torch
from torch.distributions import Bernoulli, Independent, Normal

from robotorchan.acquisition import (
    create_acquisition,
    qGaussianParameterInformationGain,
)


def likelihood(X, theta):
    loc = X[..., 0].unsqueeze(-2) * theta[:, :1]
    return Independent(Normal(loc, torch.ones_like(loc)), 1)


def sample(dist, base):
    return dist.base_dist.loc + dist.base_dist.scale * base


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
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite estimated information.")
        index = scores.argmax()
        yield {
            "problem": "linear_gaussian",
            "seed": seed,
            "samples": n,
            "method": method,
            "rmse_nats": (scores - exact).square().mean().sqrt().item(),
            "selected_design": grid[index].item(),
            "reference_regret_nats": (exact.max() - exact[index]).item(),
            "evaluation_seconds": elapsed,
        }


def binary_likelihood(X, theta):
    logits = X[..., 0].unsqueeze(-2) * theta[:, :1]
    return Independent(Bernoulli(logits=logits), 1)


def binary_sample(dist, base):
    return (base < dist.base_dist.probs).to(base)


def physical_likelihood(X, theta):
    # Saturating response with uncertain positive half-saturation constant.
    x = X[..., 0].unsqueeze(-2)
    loc = x / (theta[:, :1] + x)
    return Independent(Normal(loc, torch.full_like(loc, 0.1)), 1)


def run_finite(seed, n, problem):
    rng = torch.Generator().manual_seed(seed)
    grid = torch.linspace(0, 4, 21, dtype=torch.double).reshape(-1, 1, 1)
    if problem == "binary":
        particles = grid.new_tensor([[-1.0], [1.0]])
        probs = grid.flatten().sigmoid()
        exact = probs * (2 * probs).log() + (1 - probs) * (2 * (1 - probs)).log()
        distribution, sampler = binary_likelihood, binary_sample
        base = torch.rand(n, 1, generator=rng, dtype=grid.dtype)
    else:
        particles = grid.new_tensor([[0.5], [2.0]])
        distribution, sampler = physical_likelihood, sample
        check = distribution(grid[:1], particles)
        torch.testing.assert_close(sampler(check, grid.new_ones(2, 1)), check.base_dist.loc + 0.1)
        base = torch.randn(n, 1, generator=rng, dtype=grid.dtype)
        # Independent high-resolution normal midpoint quadrature reference.
        u = (torch.arange(4096, dtype=grid.dtype) + 0.5) / 4096
        z = torch.special.ndtri(u).reshape(-1, 1, 1)
        dist = distribution(grid, particles).base_dist
        y = dist.loc + dist.scale * z.unsqueeze(-1)
        cross = Normal(dist.loc.unsqueeze(-3), dist.scale.unsqueeze(-3))
        logp = cross.log_prob(y.unsqueeze(-2)).sum(-1)
        evidence = torch.logsumexp(logp, dim=-1) - torch.log(grid.new_tensor(2.0))
        exact = (logp.diagonal(dim1=-2, dim2=-1) - evidence).mean(dim=(0, -1))
    if not torch.isfinite(exact).all() or (exact < -1e-8).any():
        raise ValueError("Invalid finite-posterior information reference.")
    if exact.max() > torch.log(grid.new_tensor(2.0)) + 1e-8:
        raise ValueError("Reference exceeds hypothesis entropy.")
    outer = particles[torch.randint(2, (n,), generator=rng)]
    contrast = particles[torch.randint(2, (n,), generator=rng)]
    for method in ("nmc", "pce"):
        acq = create_acquisition(
            "qBayesianInformationGain",
            distribution,
            sampler,
            outer,
            contrast,
            base,
            estimator=method,
        )
        start = time.perf_counter()
        with torch.no_grad():
            scores = acq(grid)
        elapsed = time.perf_counter() - start
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite estimated information.")
        index = scores.argmax()
        yield {
            "problem": problem,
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
            for rows in (
                run(seed, n),
                run_finite(seed, n, "binary"),
                run_finite(seed, n, "saturation"),
            ):
                for row in rows:
                    print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
