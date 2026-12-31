"""Trajectory targets checked against dense Gaussian laws and conditioning."""

from dataclasses import replace

import pytest
import torch
from torch.distributions import Independent, MultivariateNormal, Normal

from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    StateSpaceNoise,
    fit_inverse_map,
    sample_inverse_smc,
)
from robotorchan.physics import PhysicalLinearDynamics, calibration_laplace
from robotorchan.temporal import kalman_filter, kalman_smoother, matern_state_space


def prior(x, d=1):
    return Independent(Normal(x.new_zeros(d), 1.0), 1)


def test_irregular_trajectory_map_and_initial_state_smoothing():
    times = torch.tensor([2.0, 2.13, 2.71, 3.0, 3.5], dtype=torch.double)
    y = times.new_tensor([torch.nan, 0.5, 0.8, 999.0, 0.7])
    mask = torch.tensor([False, True, True, False, True])
    variance = times.new_tensor([0.05, 0.1, 0.06, 0.2, 0.12])
    problem = InverseProblem(
        parameter_dim=1, observed=y, mask=mask, forward=lambda t: t * torch.ones_like(y)
    )
    system = PhysicalLinearDynamics(
        times.new_zeros(1, 1), times.new_tensor([[0.3]]), times.new_ones(1, 1)
    )
    initial = (y.new_tensor([0.2]), y.new_tensor([[0.6]]))
    noise = StateSpaceNoise(
        times=times, system=system, initial_moments=initial, noise_variance=variance
    )
    target = InversePosterior(problem=problem, noise=noise, prior=prior(y))
    u = times[mask] - times[0]
    k = 0.6 + 0.3 * torch.minimum(u[:, None], u[None, :]) + variance[mask].diag()
    points = y.new_tensor([[[-0.1], [0.3]], [[0.4], [1.1]]])
    expected = MultivariateNormal(points.expand(2, 2, 3) + 0.2, k).log_prob(y[mask])
    torch.testing.assert_close(target.log_likelihood(points), expected)
    r = noise.filter(problem, points[0, 0])
    torch.testing.assert_close(r.predicted_covariance[0], initial[1])
    torch.testing.assert_close(r.filtered_mean[0], initial[0])
    torch.testing.assert_close(r.log_likelihood, expected[0, 0])
    mean, cov = kalman_smoother(r)
    cross = u.new_full((1, 3), 0.6)
    update = torch.linalg.solve(k, cross.T).T
    torch.testing.assert_close(mean[0], initial[0] + update @ (y[mask] - 0.2 - points[0, 0]))
    torch.testing.assert_close(cov[0], initial[1] - update @ cross.T)
    h = torch.ones_like(u)
    w = torch.linalg.solve(k, h)
    v = (1 + h @ w).reciprocal()
    fit = fit_inverse_map(target, points[0])
    torch.testing.assert_close(
        fit.estimate, (v * (w @ (y[mask] - 0.2)))[None], atol=1e-7, rtol=1e-6
    )
    torch.testing.assert_close(calibration_laplace(target, fit.estimate).variance, v[None])


def test_dynamic_parameters_partial_channels_and_gradients():
    t = torch.tensor([0.0, 0.13, 0.5, 0.8], dtype=torch.double)
    y = t.new_tensor([[0.4, torch.nan], [0.3, 0.2], [torch.nan, torch.nan], [0.1, 0.6]])
    mask = y.isfinite()

    def dynamics(theta):
        return PhysicalLinearDynamics(
            -theta[:2].exp().diag(),
            t.new_tensor([[0.3, 0.05], [0.05, 0.2]]),
            t.new_tensor([[1.0, 0.2], [0.0, 1.0]]),
        )

    def initial(theta):
        return theta[2:], theta[:2].exp().diag()

    def trend(theta):
        return theta[..., 2:].unsqueeze(-2) * t[:, None]

    variance = t.new_tensor([0.05, 0.03])
    additional = t.new_tensor([[0.1, 0.04], [0.04, 0.2]])
    problem = InverseProblem(parameter_dim=4, observed=y, mask=mask, forward=trend)
    noise = StateSpaceNoise(
        times=t,
        system=dynamics,
        initial_moments=initial,
        noise_variance=variance,
        noise_covariance=additional,
    )
    target = InversePosterior(problem=problem, prior=prior(t, 4), noise=noise)
    theta = t.new_tensor([0.1, 0.3, 0.4, -0.1], requires_grad=True)
    latent, joint = dynamics(theta).joint_moments(t, *initial(theta))
    joint = joint + torch.block_diag(*([additional + variance.diag()] * len(t)))
    k = joint[mask.flatten()][:, mask.flatten()]
    density = MultivariateNormal((latent + trend(theta))[mask], k)
    expected = density.log_prob(y[mask]) + target.prior.log_prob(theta)
    actual = target(theta)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, theta)[0], torch.autograd.grad(expected, theta)[0]
    )
    filtered = noise.filter(problem, theta)
    torch.testing.assert_close(filtered.predicted_covariance[2], filtered.filtered_covariance[2])


def test_stationary_default_and_explicit_first_time_prior():
    t = torch.tensor([0.0, 0.17, 0.7], dtype=torch.double)
    system = matern_state_space(t.new_tensor(0.6), t.new_tensor(0.8), nu=0.5)
    noise = StateSpaceNoise(times=t, system=system, noise_variance=t.new_tensor(0.01))
    p = InverseProblem(parameter_dim=1, observed=t.sin(), forward=lambda theta: theta * t)
    theta = t.new_tensor([0.3])
    r = noise.filter(p, theta)
    native = kalman_filter(system, t, t.sin() - theta * t, noise.noise_variance)
    torch.testing.assert_close(r.log_likelihood, native.log_likelihood)
    torch.testing.assert_close(r.filtered_covariance, native.filtered_covariance)
    fixed = replace(noise, initial_moments=(theta, t.new_zeros(1, 1)))
    decay = torch.exp(-t / 0.6)
    k = 0.8 * (torch.exp(-torch.cdist(t[:, None], t[:, None]) / 0.6) - torch.outer(decay, decay))
    expected = MultivariateNormal(theta * (t + decay), k + 0.01 * torch.eye(len(t), dtype=t.dtype))
    torch.testing.assert_close(fixed.log_likelihood(p, theta), expected.log_prob(t.sin()))
    assert not torch.isclose(r.log_likelihood, fixed.log_likelihood(p, theta))


def test_dynamic_noise_rejects_invalid_inputs_and_extra_covariance():
    t = torch.tensor([0.0, 0.3], dtype=torch.double)
    p = InverseProblem(parameter_dim=1, observed=t, forward=lambda theta: theta * t)
    a = t.new_ones(1, 1)
    system = PhysicalLinearDynamics(-a, a, a)
    noise = StateSpaceNoise(times=t, system=system, noise_variance=t.new_tensor(0.1))
    target = InversePosterior(problem=p, prior=prior(t), noise=noise)
    with pytest.raises(ValueError, match="initial_moments"):
        target(t[:1])
    for bad in [(t[:1], -a), (t, a), (t[:1], a.float()), (t[:1], a * torch.nan)]:
        with pytest.raises(ValueError, match=r"initial_moments|semidefinite"):
            replace(noise, initial_moments=bad).filter(p, t[:1])
    with pytest.raises(ValueError, match="one parameter"):
        noise.filter(p, t[:, None])
    with pytest.raises(ValueError, match="strictly increasing"):
        replace(noise, times=t.flip(0))
    with pytest.raises(ValueError, match="positive"):
        replace(noise, noise_variance=t)
    with pytest.raises(ValueError, match="dtype"):
        replace(noise, noise_variance=t.float())
    with pytest.raises(ValueError, match="observations"):
        replace(target, noise=replace(noise, times=t[:1]))
    with pytest.raises(ValueError, match="event-shaped"):
        replace(target, noise=replace(noise, noise_variance=t.new_ones(2, 1)))
    for options in (dict(marginalize_surrogate=True), dict(discrepancy_covariance=a)):
        with pytest.raises(ValueError, match="dense covariances"):
            replace(target, **options)


def test_single_time_parameter_in_initial_state_and_smc_weights():
    t = torch.tensor([2.0], dtype=torch.double)
    problem = InverseProblem(
        parameter_dim=1, observed=t.new_tensor([0.7]), forward=lambda theta: torch.zeros_like(theta)
    )
    noise = StateSpaceNoise(
        system=matern_state_space(t[0], t[0], nu=0.5),
        times=t,
        initial_moments=lambda theta: (theta, t.new_tensor([[0.6]])),
        noise_variance=t.new_tensor([0.4]),
    )
    target = InversePosterior(problem=problem, prior=prior(t), noise=noise)
    result = sample_inverse_smc(target, seed=0, num_particles=32, move_steps=1)
    assert result.temperatures[-1] == 1
    actual = target.log_likelihood(result.particles)
    expected = Normal(result.particles[:, 0], 1.0).log_prob(problem.observed[0])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(result.weights.sum(), t.new_tensor(1.0))
