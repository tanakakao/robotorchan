"""Equal-budget inverse design on a bimodal scalar forward problem (JSON Lines)."""

import argparse
import json
from time import perf_counter

import torch
from botorch.models import SingleTaskGP
from gpytorch.settings import min_fixed_noise
from torch.distributions import Independent, Normal

from robotorchan.acquisition import qPosteriorVariance
from robotorchan.functional.uncertainty import curve_covariance
from robotorchan.inverse import (
    BoTorchForward,
    InversePosterior,
    InverseProblem,
    make_inverse_variance_reduction,
)
from robotorchan.physics.integral import trapezoid_weights

NOISE = 1e-6
METHODS = ("random", "sobol", "variance", "local", "weighted_ivr", "log_density_ivr")


def simulate(x):
    return (2 * x - 1).square() + 0.1 * torch.sin(4 * torch.pi * x)


def target(forward, prior, y):
    return InversePosterior(
        problem=InverseProblem(parameter_dim=1, observed=y, forward=forward),
        prior=prior,
        noise=Independent(Normal(torch.zeros_like(y), 0.08), 1),
        marginalize_surrogate=isinstance(forward, BoTorchForward),
    )


def moments(x, log_mass):
    z = x[:, 0]
    weights = trapezoid_weights(z)
    p = (log_mass + weights.log()).softmax(0)
    mean = p @ z
    left = p[: len(x) // 2].sum() + p[len(x) // 2] / 2
    return torch.stack([mean, p @ (z - mean).square(), left])


def log_density_scores(model, pool, ref, prior):
    # Gaussian log likelihood GP. At a node the expected reduction in density
    # variance equals squared expected density times expm1(variance reduction).
    posterior = model.posterior(torch.cat((pool, ref)))
    cov = curve_covariance(posterior)
    n = len(pool)
    var = cov.diagonal()
    reduction = cov[:n, n:].square() / (var[:n, None] + NOISE)
    log_density = prior.log_prob(ref) + posterior.mean[n:, 0] + var[n:] / 2
    log_gain = reduction + (-torch.expm1(-reduction)).log()
    return torch.logsumexp(2 * log_density + log_gain, dim=-1)


def choose(method, model, posterior, pool, ref, prior, rng):
    if method == "random":
        return torch.randint(len(pool), (), generator=rng).item()
    if method == "sobol":
        return 0
    if method == "weighted_ivr":
        acq = make_inverse_variance_reduction(posterior, ref, simulator_variance=NOISE)
        scores = acq.measurement_scores(pool).flatten()
    elif method == "log_density_ivr":
        scores = log_density_scores(model, pool, ref, prior)
    else:
        scores = qPosteriorVariance(model)(pool[:, None])
        if method == "local":
            log_mass = prior.log_prob(pool) + posterior.log_likelihood(pool)
            scores = scores * log_mass.softmax(0)
    if not torch.isfinite(scores.max()):
        raise ValueError("No finite acquisition maximum.")
    return scores.argmax().item()


@torch.no_grad()
def run(seed, method, budget=100):
    rng = torch.Generator().manual_seed(seed)
    design = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed).draw(
        256, dtype=torch.double
    )
    x, pool = design[:10], design[10:]
    grid = torch.linspace(0, 1, 4097, dtype=x.dtype)[:, None]
    ref = grid[16::32]
    y = x.new_tensor([0.36])
    prior = Independent(Normal(y.new_tensor([0.55]), 0.35), 1)
    log_prior = prior.log_prob(grid)
    exact = target(simulate, prior, y)
    truth = log_prior + exact.log_likelihood(grid)
    reference = moments(grid, truth)
    torch.testing.assert_close(reference, moments(grid[::2], truth[::2]), atol=1e-8, rtol=1e-6)
    elapsed = dict(simulate=0.0, fit=0.0, acquire=0.0, infer=0.0)
    log_gp = method == "log_density_ivr"
    values = x[:0]
    new = x
    for n in range(10, budget + 1):
        start = perf_counter()
        output = exact.log_likelihood(new)[:, None] if log_gp else simulate(new)
        values = torch.cat((values, output))
        elapsed["simulate"] += perf_counter() - start
        start = perf_counter()
        # Preserve the declared variance after log likelihood standardization.
        with min_fixed_noise(double_value=1e-10):
            model = SingleTaskGP(x, values, torch.full_like(values, NOISE))
        posterior = None if log_gp else target(BoTorchForward(model), prior, y)
        model.posterior(x[:1])  # populate prediction caches before timing acquisition
        elapsed["fit"] += perf_counter() - start
        if n in (10, 25, 50, 100, budget):
            start = perf_counter()
            if log_gp:
                pred = model.posterior(grid[:, None])
                log_like = pred.mean[:, 0, 0] + pred.variance[:, 0, 0] / 2
            else:
                log_like = posterior.log_likelihood(grid)
            log_mass = log_prior + log_like
            estimate = moments(grid, log_mass)
            torch.testing.assert_close(
                estimate, moments(grid[::2], log_mass[::2]), atol=1e-8, rtol=1e-6
            )
            elapsed["infer"] += perf_counter() - start
            yield dict(
                seed=seed,
                method=method,
                calls=n,
                seconds=elapsed.copy(),
                reference=reference.tolist(),
                estimate=estimate.tolist(),
                errors=(estimate - reference).abs().tolist(),
            )
        if n < budget:
            start = perf_counter()
            i = choose(method, model, posterior, pool, ref, prior, rng)
            new = pool[i : i + 1]
            x = torch.cat((x, new))
            pool = torch.cat((pool[:i], pool[i + 1 :]))
            elapsed["acquire"] += perf_counter() - start


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--budget", type=int, default=25, choices=range(10, 101))
    args = parser.parse_args()
    for seed in args.seeds:
        for method in METHODS:
            for row in run(seed, method, args.budget):
                print(json.dumps(row, allow_nan=False), flush=True)
