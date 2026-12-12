import pytest
import torch
from torch.distributions import MultivariateNormal

from robotorchan.physics.calibration import (
    calibration_laplace,
    fit_calibration_map,
    fit_calibration_variational,
    gaussian_calibration_log_likelihood,
    sample_calibration_mcmc,
)


def test_linear_gaussian_calibration():
    x = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=torch.double)
    y = torch.tensor([1.0, 2.0, 4.0], dtype=x.dtype)
    covariance = 0.2 * torch.eye(3, dtype=x.dtype) + 0.1 * torch.ones(3, 3, dtype=x.dtype)
    identity = torch.eye(2, dtype=x.dtype)

    def log_density(theta):
        likelihood = gaussian_calibration_log_likelihood(y, x @ theta, covariance)
        return likelihood - theta.square().sum() / 2

    precision = identity + x.mT @ torch.linalg.solve(covariance, x)
    expected = torch.linalg.solve(precision, x.mT @ torch.linalg.solve(covariance, y))
    result = fit_calibration_map(log_density, torch.zeros(2, dtype=x.dtype))
    torch.testing.assert_close(result.mode, expected, atol=1e-5, rtol=1e-5)
    assert result.gradient_norm < 1e-4
    posterior = calibration_laplace(log_density, result.mode)
    torch.testing.assert_close(posterior.covariance_matrix, torch.linalg.inv(precision))


def test_flat_direction_rejected():
    with pytest.raises(ValueError, match="positive definite"):
        calibration_laplace(lambda t: -t[0].square(), torch.zeros(2, dtype=torch.double))


def test_likelihood_matches_distribution():
    y = torch.tensor([1.0, 2.0], dtype=torch.double)
    mean = torch.zeros_like(y)
    cov = torch.eye(2, dtype=y.dtype)
    torch.testing.assert_close(
        gaussian_calibration_log_likelihood(y, mean, cov),
        MultivariateNormal(mean, cov).log_prob(y),
    )


def test_metropolis_gaussian_moments():
    mean = torch.tensor([1.0, -0.5], dtype=torch.double)
    scale = torch.tensor([0.7, 1.2], dtype=mean.dtype)

    def log_density(theta):
        return -0.5 * ((theta - mean) / scale).square().sum()

    result = sample_calibration_mcmc(
        log_density,
        torch.zeros(4, 2, dtype=mean.dtype),
        num_samples=3000,
        warmup=500,
        proposal_scale=1.0,
        generator=torch.Generator().manual_seed(42),
    )
    assert result.samples.shape == (4, 3000, 2)
    assert ((result.acceptance_rate > 0.1) & (result.acceptance_rate < 0.9)).all()
    draws = result.samples.flatten(0, 1)
    torch.testing.assert_close(draws.mean(0), mean, atol=0.12, rtol=0)
    torch.testing.assert_close(draws.std(0), scale, atol=0.12, rtol=0)


def test_metropolis_rejects_outside_support():
    initial = torch.tensor([0.5], dtype=torch.double)

    def log_density(theta):
        return theta.new_tensor(0.0 if 0 < theta[0] < 1 else -float("inf"))

    result = sample_calibration_mcmc(
        log_density, initial, num_samples=100, warmup=0, proposal_scale=2.0
    )
    assert ((result.samples > 0) & (result.samples < 1)).all()


def test_variational_gaussian_moments():
    mean = torch.tensor([1.0, -0.5], dtype=torch.double)
    scale = torch.tensor([0.7, 1.2], dtype=mean.dtype)

    def log_density(theta):
        return -0.5 * ((theta - mean) / scale).square().sum()

    result = fit_calibration_variational(
        log_density,
        torch.zeros_like(mean),
        num_steps=500,
        mc_samples=64,
        generator=torch.Generator().manual_seed(23),
    )
    torch.testing.assert_close(result.posterior.mean, mean, atol=0.15, rtol=0)
    torch.testing.assert_close(result.posterior.stddev, scale, atol=0.15, rtol=0)
    assert result.elbo_history.shape == (500,)
    assert torch.isfinite(result.elbo_history).all()
