"""Phase 1 prototype: joint Gaussian conditioning through public calibration APIs."""

import pytest
import torch
from torch.distributions import MultivariateNormal

from robotorchan.acquisition.active_learning.parameter_design import (
    gaussian_parameter_posterior_covariance,
)
from robotorchan.physics import (
    GaussianCalibration,
    calibration_identifiability,
    calibration_laplace,
    fit_calibration_map,
)


@pytest.mark.parametrize("rank", [2, 1])
def test_linear_inverse_conditioning(rank):
    design = torch.tensor([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    if rank == 1:
        design[:, 1] = design[:, 0]
    observed = design.new_tensor([1.0, 2.0, 4.0])
    noise = design.new_tensor([0.2, 0.3, 0.4])
    prior = MultivariateNormal(
        design.new_tensor([0.5, -0.3]), design.new_tensor([[1.0, 0.25], [0.25, 0.8]])
    )

    def discrepancy(x, z, theta):
        # Independent random intercept shared by all observations.
        return 0.1 * x[:, :1] @ z[:, :1].mT

    calls = 0

    def forward(x, theta):
        nonlocal calls
        calls += 1
        return x @ theta

    problem = GaussianCalibration(design, observed, forward, discrepancy, noise, prior.log_prob)
    fit = fit_calibration_map(problem, prior.mean)
    posterior = calibration_laplace(problem, fit.mode)

    # Condition in observation space independently of the parameter Hessian.
    residual = torch.diag(noise) + 0.1
    cross = prior.covariance_matrix @ design.mT
    factor = torch.linalg.cholesky(design @ cross + residual)
    gain = torch.cholesky_solve(cross.mT, factor).mT
    mean = prior.mean + gain @ (observed - design @ prior.mean)
    covariance = prior.covariance_matrix - gain @ cross.mT
    update = gaussian_parameter_posterior_covariance(design, prior.covariance_matrix, residual)
    diagnostic = calibration_identifiability(lambda t: design @ t, fit.mode, covariance=residual)
    print(
        f"rank={rank} calls={calls} gradient={fit.gradient_norm.item():.3e} "
        f"mean_error={(posterior.mean - mean).abs().max().item():.3e} "
        f"cov_error={(posterior.covariance_matrix - covariance).abs().max().item():.3e} "
        f"design_error={(update - covariance).abs().max().item():.3e}"
    )
    assert diagnostic.rank == rank
    assert fit.gradient_norm < 1e-5
    torch.testing.assert_close(posterior.mean, mean, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(posterior.covariance_matrix, covariance, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(update, covariance, rtol=1e-6, atol=1e-8)
