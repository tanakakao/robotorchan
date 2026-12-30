"""Reproduce the Gaussian location ABC and synthetic likelihood checks."""

import json
from dataclasses import replace
from time import perf_counter

import torch
from scipy.stats import binomtest, norm, truncnorm
from torch.distributions import Independent, Normal

from robotorchan.benchmarks import compare_paired_bootstrap
from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    gaussian_synthetic_log_likelihood,
    sample_rejection_abc,
)

PROPOSALS = 131072
SEEDS = range(1000, 1020)


def simulate(theta):
    return theta + torch.randn(len(theta), 2, dtype=theta.dtype)


def average(z):
    return z.mean(-1, keepdim=True)


def first(z):
    return z[..., :1]


def event_reference(summary, tolerance):
    # z is the observed mean of k readings under a N(0,1) location prior.
    z, k = (1.0, 2) if summary is average else (0.0, 1)
    sd = (1 + 1 / k) ** 0.5
    a, b = (z - tolerance) / sd, (z + tolerance) / sd
    m, v = truncnorm.stats(a, b, scale=sd, moments="mv")
    return dict(
        rate=norm.cdf(b) - norm.cdf(a),
        mean=k * m / (k + 1),
        variance=1 / (k + 1) + v * (k / (k + 1)) ** 2,
    )


def calibration(problem, prior):
    ranks, extra, shortfalls = [], [], {}
    for seed in range(3000, 3200):
        rng = torch.Generator().manual_seed(seed)
        x = torch.randn(3, dtype=torch.double, generator=rng)
        shift = (torch.rand(1, dtype=torch.double, generator=rng) - 0.5) * 0.5
        observed = x[:1] + x[1:] + shift
        draws = []
        # Keep the fixed-budget ranks separate from any additional batches.
        for batch in range(1, 6):
            result = sample_rejection_abc(
                replace(problem, observed=observed),
                prior,
                num_proposals=PROPOSALS,
                tolerance=0.25,
                seed=seed + 10000 * batch,
                summary=average,
            )
            draws.append(result.samples)
            samples = torch.cat(draws)
            if len(samples) >= 99:
                rank = int((samples[:99] < x[0]).sum())
                (ranks if batch == 1 else extra).append(rank)
                break
            if batch == 1:
                shortfalls[seed] = len(samples)
        else:
            raise RuntimeError(f"Insufficient accepted draws for seed {seed} after five batches.")
        if batch > 1:
            print(json.dumps(dict(seed=seed, total_batches=batch, accepted=len(samples))))
    print(json.dumps(dict(initial_shortfalls=shortfalls)))
    for values in (ranks, ranks + extra):
        r = torch.tensor(values)
        count = int(((r >= 5) & (r < 95)).sum())
        interval = binomtest(count, len(r)).proportion_ci(method="wilson")
        print(
            json.dumps(
                dict(
                    datasets=len(r),
                    histogram=torch.bincount(r // 10, minlength=10).tolist(),
                    covered=count,
                    wilson=list(interval),
                )
            )
        )


def run():
    y = torch.tensor([0.0, 2.0], dtype=torch.double)
    problem = InverseProblem(parameter_dim=1, forward=simulate, observed=y)
    prior = Independent(Normal(y.new_zeros(1), 1), 1)
    baseline = None
    for summary, eps in [(average, 0.05), (average, 0.25), (average, 1.0), (first, 0.05)]:
        start = perf_counter()
        curves = {}
        for seed in SEEDS:
            result = sample_rejection_abc(
                problem, prior, num_proposals=PROPOSALS, seed=seed, tolerance=eps, summary=summary
            )
            x = result.samples
            curves[seed] = y.new_tensor([len(x), x.mean(), x.var()])
        stats = torch.stack(list(curves.values()))
        row = dict(
            summary=summary.__name__,
            tolerance=eps,
            reference=event_reference(summary, eps),
            fields=["accepted", "mean", "variance"],
            estimate=stats.mean(0).tolist(),
            se=(stats.std(0) / len(SEEDS) ** 0.5).tolist(),
            seconds=perf_counter() - start,
        )
        if baseline is None:
            baseline = curves
        else:
            diff = compare_paired_bootstrap(
                curves, baseline, seed=4000, n_resamples=10000
            ).difference
            row.update(
                delta=diff.mean.tolist(), lower=diff.lower.tolist(), upper=diff.upper.tolist()
            )
        print(json.dumps(row, allow_nan=False))

    direct = InversePosterior(
        problem=replace(problem, forward=lambda t: t.expand(*t.shape[:-1], 2)),
        prior=prior,
        noise=Independent(Normal(y.new_zeros(2), 1), 1),
    )
    theta = y.new_tensor([0.5])
    truth = direct.log_likelihood(theta)
    for n in (10, 25, 50, 100):
        start = perf_counter()
        error = torch.stack(
            [
                gaussian_synthetic_log_likelihood(
                    problem, theta, num_replicates=n, seed=s
                ).log_likelihood
                - truth
                for s in SEEDS
            ]
        )
        print(
            json.dumps(
                dict(
                    replicates=n,
                    reference=truth.item(),
                    bias=error.mean().item(),
                    mae=error.abs().mean().item(),
                    se=error.abs().std().item() / len(SEEDS) ** 0.5,
                    seconds=perf_counter() - start,
                ),
                allow_nan=False,
            )
        )
    start = perf_counter()
    calibration(problem, prior)
    print(json.dumps(dict(calibration_seconds=perf_counter() - start)))


if __name__ == "__main__":
    run()
