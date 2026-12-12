import pytest
import torch
from torch.distributions import MultivariateNormal

from robotorchan.physics.calibration import (
    calibration_laplace,
    fit_calibration_map,
    gaussian_calibration_log_likelihood,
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
