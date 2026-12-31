"""Initial uncertainty and dependence in a Gaussian trajectory (CPU float64 JSON Lines)."""

import json
from dataclasses import replace
from time import perf_counter

import torch
from scipy.stats import binomtest
from torch.distributions import Independent, MultivariateNormal, Normal

from robotorchan.benchmarks import compare_paired_bootstrap
from robotorchan.inverse import InversePosterior, InverseProblem, StateSpaceNoise
from robotorchan.physics import PhysicalLinearDynamics
from robotorchan.temporal import kalman_smoother


def compare():
    start = perf_counter()
    t = torch.tensor([0, 0.07, 0.25, 0.6, 1.1, 1.4, 2], dtype=torch.double)
    mask = torch.arange(len(t)) != 2
    u = t[mask]
    # Dense Brownian covariance calculated independently of the filter.
    k = (
        0.36
        + 0.12 * torch.minimum(u[:, None], u[None, :])
        + 0.04 * torch.eye(len(u), dtype=t.dtype)
    )
    h = torch.ones_like(u)
    w = torch.linalg.solve(k, h)
    exact_var = (1 + h @ w).reciprocal()
    levels = t.new_tensor([[-1.0], [0.0], [1.0]])
    prior = Independent(Normal(t.new_zeros(1), 1.0), 1)
    reference = MultivariateNormal(0.2 * h + levels, k)
    noise = StateSpaceNoise(
        system=PhysicalLinearDynamics(t.new_zeros(1, 1), t.new_tensor([[0.12]]), t.new_ones(1, 1)),
        times=t,
        initial_moments=(t.new_tensor([0.2]), t.new_tensor([[0.36]])),
        noise_variance=t.new_tensor(0.04),
    )
    models = {
        "joint": noise,
        "fixed": replace(noise, initial_moments=(t.new_tensor([0.2]), t.new_zeros(1, 1))),
        "diagonal": Independent(Normal(0.2 * h, k.diagonal().sqrt()), 1),
    }
    metrics = {name: {} for name in models}
    errors = []
    for seed in range(3000, 3200):
        rng = torch.Generator().manual_seed(seed)
        truth, initial = torch.randn(2, dtype=t.dtype, generator=rng)
        increments = (
            torch.randn(len(t) - 1, dtype=t.dtype, generator=rng) * (0.12 * t.diff()).sqrt()
        )
        path = 0.2 + 0.6 * initial + torch.cat((t.new_zeros(1), increments)).cumsum(0)
        y = truth + path + 0.2 * torch.randn(len(t), dtype=t.dtype, generator=rng)
        problem = InverseProblem(
            parameter_dim=1,
            observed=y,
            mask=mask,
            forward=lambda theta: theta.expand(*theta.shape[:-1], len(t)),
        )
        exact_mean = exact_var * (w @ (y[mask] - 0.2))
        draws = torch.randn(99, dtype=t.dtype, generator=rng)
        for name, model in models.items():
            target = InversePosterior(problem=problem, prior=prior, noise=model)
            likelihood = target.log_likelihood(levels)
            # Evaluate the quadratic log target at three locations.
            left, middle, right = likelihood + prior.log_prob(levels)
            var = 1 / (2 * middle - left - right)
            mean = var * (right - left) / 2
            if name == "joint":
                sm, sc = kalman_smoother(noise.filter(problem, levels[1]))
                observed = torch.cat((likelihood, torch.stack((mean, var, sm[0, 0], sc[0, 0, 0]))))
                expected = torch.cat(
                    (
                        reference.log_prob(y[mask]),
                        torch.stack(
                            (
                                exact_mean,
                                exact_var,
                                0.2 + 0.36 * (w @ (y[mask] - 0.2)),
                                0.36 - 0.36**2 * (w @ h),
                            )
                        ),
                    )
                )
                torch.testing.assert_close(observed, expected, rtol=1e-6, atol=1e-8)
                errors.append((observed - expected).abs())
            covered = (mean - truth).abs() <= 1.6448536269514722 * var.sqrt()
            rank = (mean + var.sqrt() * draws < truth).sum()
            metrics[name][seed] = torch.stack(((mean - exact_mean).abs(), var, covered, rank))
    print(
        json.dumps(
            dict(max_errors=torch.stack(errors).amax(0).tolist(), seconds=perf_counter() - start)
        )
    )
    for name, rows in metrics.items():
        x = torch.stack(list(rows.values()))
        interval = binomtest(int(x[:, 2].sum()), len(x)).proportion_ci(method="wilson")
        print(
            json.dumps(
                dict(
                    method=name,
                    mean_error_variance_coverage=x.mean(0)[:3].tolist(),
                    wilson=list(interval),
                    ranks=torch.bincount(x[:, 3].long() // 10, minlength=10).tolist(),
                )
            )
        )
        if name != "joint":
            delta = compare_paired_bootstrap(
                metrics["joint"], rows, n_resamples=10000, seed=4000
            ).difference
            print(
                json.dumps(
                    dict(
                        joint_minus=name,
                        mean=delta.mean[:3].tolist(),
                        lower=delta.lower[:3].tolist(),
                        upper=delta.upper[:3].tolist(),
                    )
                )
            )


if __name__ == "__main__":
    with torch.no_grad():
        compare()
