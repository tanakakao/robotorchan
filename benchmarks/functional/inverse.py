"""CPU float64 checks for correlated sensors and irregular curve inversion (JSON Lines)."""

import json
from dataclasses import replace
from time import perf_counter

import torch
from scipy.stats import binomtest
from torch.distributions import Independent, MultivariateNormal, Normal, Uniform

from robotorchan.benchmarks import compare_paired_bootstrap
from robotorchan.functional import FunctionalData, make_functional_output_gp
from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    LinearObservation,
    evaluate_surrogate,
    make_functional_inverse_posterior,
)
from robotorchan.physics.integral import trapezoid_weights


def correlated_sensors():
    start = perf_counter()
    unit = torch.ones(4)
    noise = 0.25 + 0.04 * torch.eye(4)
    prior = Independent(Normal(torch.zeros(1), 1.0), 1)
    # Common offset and independent residuals give a closed-form sufficient statistic.
    reference_var = 1 / (1 + 1 / (0.25 + 0.04 / 4))
    results = {"joint": {}, "pointwise": {}}
    for seed in range(3000, 3200):
        rng = torch.Generator().manual_seed(seed)
        truth, common = torch.randn(2, generator=rng)
        y = truth + 0.5 * common + 0.2 * torch.randn(4, generator=rng)
        reference_mean = y.mean() * (1 - reference_var)
        problem = InverseProblem(parameter_dim=1, forward=lambda t: t * unit, observed=y)
        z = torch.randn(99, generator=rng)
        for name, covariance in (("joint", noise), ("pointwise", noise.diagonal().diag())):
            target = InversePosterior(problem=problem, prior=prior, noise=covariance)
            # A quadratic log density determines its moments from three ordinates.
            left, center, right = [target(torch.tensor([t])) for t in (-1.0, 0.0, 1.0)]
            variance = 1 / (2 * center - left - right)
            mean = variance * (right - left) / 2
            if name == "joint":
                torch.testing.assert_close(mean, reference_mean, rtol=1e-6, atol=1e-8)
                torch.testing.assert_close(variance, torch.tensor(reference_var))
            covered = (truth - mean).abs() <= 1.6448536269514722 * variance.sqrt()
            rank = (mean + variance.sqrt() * z < truth).sum()
            results[name][seed] = torch.stack(
                ((mean - reference_mean).abs(), variance, covered, rank)
            )
    for name, rows in results.items():
        x = torch.stack(list(rows.values()))
        interval = binomtest(int(x[:, 2].sum()), len(x)).proportion_ci(method="wilson")
        print(
            json.dumps(
                dict(
                    sensors=name,
                    n=len(x),
                    mean_error_variance_coverage=x.mean(0)[:3].tolist(),
                    wilson=list(interval),
                    ranks=torch.bincount(x[:, 3].long() // 10, minlength=10).tolist(),
                )
            )
        )
    diff = compare_paired_bootstrap(
        *({seed: row[:3] for seed, row in rows.items()} for rows in results.values()),
        n_resamples=10000,
        seed=4000,
    ).difference
    print(
        json.dumps(
            dict(
                joint_minus_pointwise=diff.mean.tolist(),
                lower=diff.lower.tolist(),
                upper=diff.upper.tolist(),
                seconds=perf_counter() - start,
            )
        )
    )


def simulate(theta, grid):
    return theta * (1 + grid.square())


def irregular_curves():
    start = perf_counter()
    x = torch.linspace(0, 1, 10)[:, None]
    nodes = torch.tensor([0.0, 0.1, 0.35, 0.8, 1.0])
    training = FunctionalData(nodes, simulate(x, nodes))
    model = make_functional_output_gp(x, training)
    grid = torch.tensor([0.0, 0.08, 0.23, 0.42, 0.47, 0.65, 0.9, 1.0])
    y = simulate(torch.tensor([[0.43]]), grid)
    y[:, [0, 2, 7]] = torch.nan
    sensors = torch.eye(len(grid))[y[0].isfinite()]
    data = FunctionalData(grid, y, y.isfinite(), torch.full_like(y, 0.05**2))
    prior = Independent(Uniform(torch.zeros(1), torch.ones(1)), 1)
    target = make_functional_inverse_posterior(model, data, prior)
    print(json.dumps(dict(training_curves=len(x), setup_seconds=perf_counter() - start)))
    previous = {}
    for size in (2049, 4097):
        start = perf_counter()
        t = torch.linspace(0, 1, size)
        theta = t[:, None]
        likelihood = target.log_likelihood(theta)
        rows = torch.stack(torch.broadcast_tensors(theta, grid), -1)
        native = model.posterior(rows, observation_noise=False)
        mu = native.mean.squeeze(-1) @ sensors.T
        k = sensors @ native.distribution.covariance_matrix @ sensors.T
        reference = MultivariateNormal(mu, k + 0.05**2 * torch.eye(len(sensors)))
        dense = reference.log_prob(y[0, y[0].isfinite()])
        torch.testing.assert_close(likelihood, dense, rtol=1e-6, atol=1e-8)
        result, cov = evaluate_surrogate(target.problem, theta)
        pointwise = Normal(result.predicted, (0.05**2 + cov.diagonal(dim1=-2, dim2=-1)).sqrt())
        scores = {
            "direct": target.noise.log_prob(result.observed - simulate(theta, grid) @ sensors.T),
            "plugin": replace(target, marginalize_surrogate=False).log_likelihood(theta),
            "joint": likelihood,
            "pointwise": pointwise.log_prob(result.observed).sum(-1),
        }
        moments = {}
        for name, score in scores.items():
            p = (score + trapezoid_weights(t).log()).softmax(0)
            mean = p @ t
            moments[name] = torch.stack((mean, p @ (t - mean).square()))
            if previous:
                torch.testing.assert_close(moments[name], previous[name], rtol=1e-6, atol=1e-8)
        previous = moments
        print(
            json.dumps(
                dict(
                    nodes=size,
                    max_log_error=(dense - likelihood).abs().max().item(),
                    moments={k: v.tolist() for k, v in moments.items()},
                    seconds=perf_counter() - start,
                )
            )
        )
    for size in (17, 33, 65):
        nodes = torch.linspace(0, 1, size).square()
        operator = LinearObservation(trapezoid_weights(nodes)[None])
        error = operator(simulate(0.43, nodes)) - 0.43 * 4 / 3
        print(json.dumps(dict(nodes=size, area_error=error.item())))


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    with torch.no_grad():
        correlated_sensors()
        irregular_curves()
