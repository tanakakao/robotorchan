"""Field reduction and a two-mode mixing stress test (JSON Lines)."""

import json
from time import perf_counter

import torch
from torch.distributions import Independent, Normal

from robotorchan.acquisition.active_learning.parameter_design import (
    gaussian_parameter_posterior_covariance,
)
from robotorchan.functional import FunctionalBasis
from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    fit_inverse_map,
    inverse_chain_diagnostics,
    inverse_identifiability,
)
from robotorchan.physics import (
    calibration_laplace,
    calibration_prior_sensitivity,
    sample_calibration_mcmc,
)
from robotorchan.physics.integral import trapezoid_weights
from robotorchan.sensitivity import local_sensitivity


def check(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)


def compare_mode(target, estimate, covariance, expected):
    # The exact quadratic Hessian is constant, including away from the mode.
    point = estimate.detach().requires_grad_()
    score = torch.autograd.grad(target(point), point)[0]
    corrected = estimate + covariance @ score
    check(corrected, expected)
    return dict(
        error=(estimate - expected).norm().item(),
        within_tolerance=torch.allclose(estimate, expected, rtol=1e-6, atol=1e-8),
        newton_error=(corrected - expected).norm().item(),
    )


def linear():
    start = perf_counter()
    grid = torch.arange(256, dtype=torch.double)
    design = torch.stack((torch.ones_like(grid), (grid - 127.5).sign())) / 16
    null = (2 * (grid % 2) - 1) / 16
    noise = grid.new_tensor([1.0, 0.25]).diag()
    y = grid.new_tensor([1.0, -1.25])
    calls = 0

    def forward(field):
        nonlocal calls
        calls += field.numel() // grid.numel()
        return field @ design.mT

    problem = InverseProblem(parameter_dim=256, observed=y, forward=forward)
    zero = torch.zeros_like(grid)
    diagnostic = inverse_identifiability(problem, zero, covariance=noise)
    assert diagnostic.rank == 2
    rows = diagnostic.right_singular_vectors[: diagnostic.rank]
    basis = FunctionalBasis(grid, rows.mT)
    check(local_sensitivity(forward, zero, output_index=0), design[0])
    # For orthonormal measurement rows, each observed coordinate updates independently.
    mean = (y / (1 + noise.diag())) @ design
    covariance = gaussian_parameter_posterior_covariance(
        design, torch.eye(256, dtype=grid.dtype), noise
    )
    check(covariance @ null, null)
    priors = [Independent(Normal(center, 1.0), 1) for center in (-null, null)]
    target = InversePosterior(problem=problem, prior=priors[0], noise=noise)
    fits = calibration_prior_sensitivity(target.log_likelihood, [p.log_prob for p in priors], zero)
    errors = []
    for fit, prior in zip(fits, priors, strict=True):
        expected = mean + prior.mean
        current = InversePosterior(problem=problem, prior=prior, noise=noise)
        errors.append(compare_mode(current, fit.mode, covariance, expected))

    reduced = InverseProblem(
        parameter_dim=basis.output_dim,
        observed=y,
        forward=lambda z: forward(basis.inverse_transform(z)),
    )
    posterior = InversePosterior(
        problem=reduced, prior=Independent(Normal(torch.zeros_like(y), 1.0), 1), noise=noise
    )
    result = fit_inverse_map(posterior, torch.zeros_like(y)[None])
    approx = calibration_laplace(posterior, result.estimate)
    decoded = basis.inverse_transform(approx.mean)
    reduced_errors = compare_mode(posterior, result.estimate, approx.covariance_matrix, rows @ mean)
    reference = rows @ covariance @ rows.mT
    check(approx.covariance_matrix, reference)
    lifted = rows.mT @ approx.covariance_matrix @ rows
    print(
        json.dumps(
            dict(
                case="linear",
                seconds=perf_counter() - start,
                calls=calls,
                rank=diagnostic.rank,
                singular=diagnostic.singular_values.tolist(),
                full_errors=errors,
                reduced_errors=reduced_errors,
                null_means=[(f.mode @ null).item() for f in fits],
                null_variance=(null @ covariance @ null).item(),
                fixed_variance=(null @ lifted @ null).item(),
                mean_error=(decoded - mean).norm().item(),
                covariance_error=(approx.covariance_matrix - reference).norm().item(),
                gradients=[f.gradient_norm.item() for f in fits]
                + result.projected_gradient_norms.tolist(),
            )
        )
    )


def quadratic(seeds):
    start = perf_counter()
    y = torch.ones(1, dtype=torch.double)
    calls = 0

    def forward(z):
        nonlocal calls
        calls += z.numel()
        return z.square()

    problem = InverseProblem(parameter_dim=1, observed=y, forward=forward)
    noise = y.new_tensor([[0.01]])
    prior = Independent(Normal(0 * y, 1.0), 1)
    target = InversePosterior(problem=problem, prior=prior, noise=noise)
    starts = torch.stack((-y, y))
    fit = fit_inverse_map(target, starts)
    check(fit.estimates, starts * 0.995**0.5)
    ranks = [inverse_identifiability(problem, z, covariance=noise).rank for z in fit.estimates]
    assert ranks == [1, 1]
    moments = []
    for limit, count in ((3, 4097), (5, 8193)):
        z = torch.linspace(-limit, limit, count, dtype=y.dtype)
        scores = prior.log_prob(z[:, None]) + target.log_likelihood(z[:, None])
        w = (scores + trapezoid_weights(z).log()).softmax(0)
        mean = w @ z
        moments.append(torch.stack((mean, w @ (z - mean).square(), w @ (1 + z.sign()) / 2)))
    check(*moments)
    check(moments[-1][2], y.new_tensor(0.5))
    print(
        json.dumps(
            dict(
                case="quadratic",
                modes=fit.estimates.flatten().tolist(),
                ranks=ranks,
                gradients=fit.projected_gradient_norms.tolist(),
                reference=moments[-1].tolist(),
                change=(moments[0] - moments[1]).abs().tolist(),
                calls=calls,
                seconds=perf_counter() - start,
            )
        )
    )
    for seed in seeds:
        start = perf_counter()
        calls = 0
        run = sample_calibration_mcmc(
            target,
            starts.repeat_interleave(2, dim=0),
            num_samples=512,
            warmup=128,
            proposal_scale=0.1,
            generator=torch.Generator().manual_seed(seed),
        )
        stats = inverse_chain_diagnostics(run.samples)
        draws = run.samples[..., 0]
        mass = (draws > 0).double().mean(-1)
        estimates = torch.stack((draws.mean(), draws.var(correction=0), mass.mean()))
        print(
            json.dumps(
                dict(
                    case="walk",
                    seed=seed,
                    calls=calls,
                    seconds=perf_counter() - start,
                    errors=(estimates - moments[-1]).tolist(),
                    positive=mass.tolist(),
                    acceptance=run.acceptance_rate.tolist(),
                    rhat=stats.rhat.item(),
                    bulk=stats.bulk_ess.item(),
                    tail=stats.tail_ess.item(),
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    linear()
    quadratic(range(1000, 1020))
