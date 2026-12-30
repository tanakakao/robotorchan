"""Single-round neural posterior checks for the Gaussian location example."""

import json
import sys
from contextlib import redirect_stdout
from time import perf_counter

import torch
from scipy.stats import binomtest
from torch.distributions import Independent, Normal

from robotorchan.benchmarks import compare_paired_bootstrap
from robotorchan.inverse import InverseProblem, fit_inverse_sbi
from robotorchan.physics.integral import trapezoid_weights

METHODS = ("SNPE", "SNLE", "SNRE")


def simulate(theta):
    return theta + torch.randn(len(theta), 2, dtype=theta.dtype)


def probabilities(posterior, grid, x=None):
    scores = posterior.potential(grid[:, None], x=x).double()
    if scores.shape != grid.shape or not torch.isfinite(scores).all():
        raise ValueError("Invalid posterior potential.")
    return (scores + trapezoid_weights(grid.double()).log()).softmax(0)


def moments(posterior, grid):
    w = probabilities(posterior, grid)
    z = grid.double()
    mean = w @ z
    return torch.stack((mean, w @ (z - mean).square()))


def rank_check(posterior, grid):
    ranks = []
    for seed in range(3000, 3200):
        data = torch.randn(3, generator=torch.Generator().manual_seed(seed))
        weights = probabilities(posterior, grid, data[0] + data[1:])
        index = torch.multinomial(
            weights, 99, replacement=True, generator=torch.Generator().manual_seed(seed + 10000)
        )
        ranks.append(int((grid[index] < data[0]).sum()))
    r = torch.tensor(ranks)
    covered = int(((r >= 5) & (r < 95)).sum())
    return dict(
        histogram=torch.bincount(r // 10, minlength=10).tolist(),
        covered=covered,
        wilson=list(binomtest(covered, len(r)).proportion_ci(method="wilson")),
    )


def run():
    problem = InverseProblem(parameter_dim=1, observed=torch.tensor([0.0, 2.0]), forward=simulate)
    prior = Independent(Normal(torch.zeros(1), 1.0), 1)
    reference = torch.tensor([2 / 3, 1 / 3], dtype=torch.double)
    coarse = torch.linspace(-8, 8, 4097)
    fine = torch.linspace(-16, 16, 16385)
    errors = {method: {} for method in METHODS}
    for seed in range(1000, 1020):
        for method in METHODS:
            start = perf_counter()
            with redirect_stdout(sys.stderr):
                fit = fit_inverse_sbi(
                    problem,
                    prior,
                    method=method,
                    num_simulations=1024,
                    seed=seed,
                    max_num_epochs=50,
                )
            trained = perf_counter()
            estimate = moments(fit.posterior, fine)
            check = moments(fit.posterior, coarse)
            errors[method][seed] = (estimate - reference).abs()
            row = dict(
                method=method,
                seed=seed,
                epochs=fit.epochs_trained,
                converged=fit.converged,
                outside=fit.outside_training_range.tolist(),
                calls=fit.evaluations,
                estimate=estimate.tolist(),
                absolute_error=errors[method][seed].tolist(),
                resolved=torch.allclose(check, estimate, rtol=1e-6, atol=1e-8),
                grid_change=(estimate - check).abs().tolist(),
                fit_seconds=trained - start,
                grid_seconds=perf_counter() - trained,
            )
            if seed == 1000:
                row["ranks"] = rank_check(fit.posterior, fine)
            print(json.dumps(row, allow_nan=False), flush=True)
    for method in METHODS[1:]:
        diff = compare_paired_bootstrap(
            errors[method], errors["SNPE"], seed=4000, n_resamples=10000
        ).difference
        print(
            json.dumps(
                dict(
                    comparison=f"{method} minus SNPE",
                    delta=diff.mean.tolist(),
                    lower=diff.lower.tolist(),
                    upper=diff.upper.tolist(),
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    run()
