"""Gaussian shape inequalities and local nonlinear approximation contracts."""

import math

import pytest
import torch
from gpytorch.kernels import ScaleKernel
from gpytorch.means import ZeroMean

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    DirectionalDerivativeRBFKernel,
    condition_gaussian_inequalities,
    differential_inputs,
    inequality_probability,
    linearize_scalar_constraint,
)


def test_exact_single_halfspace_moments():
    mean = torch.zeros(2, dtype=torch.double)
    cov = mean.new_tensor([[1.0, 0.6], [0.6, 1.0]])
    lower = mean.new_zeros(1)
    updated, variance = condition_gaussian_inequalities(mean, cov, lower, indices=(0,))
    column = cov[:, 0]
    torch.testing.assert_close(updated, column * math.sqrt(2 / math.pi))
    torch.testing.assert_close(variance, cov - torch.outer(column, column) * (2 / math.pi))
    probability = inequality_probability(mean, cov.diagonal(), mean)
    torch.testing.assert_close(probability, mean.new_full((2,), 0.5))


def test_soft_independent_constraints_and_invalid_inputs():
    mean = torch.zeros(2, dtype=torch.double)
    cov = torch.eye(2, dtype=mean.dtype)
    updated, variance = condition_gaussian_inequalities(
        mean, cov, mean, indices=(0, 1), softness=1.0
    )
    torch.testing.assert_close(updated, mean.new_full((2,), 1 / math.sqrt(math.pi)))
    torch.testing.assert_close(variance, cov * (1 - 1 / math.pi))
    with pytest.raises(ValueError, match="distinct"):
        condition_gaussian_inequalities(mean, cov, mean, indices=(0, 0))
    with pytest.raises(ValueError, match="positive semidefinite"):
        condition_gaussian_inequalities(mean, -cov, mean, indices=(0, 1))


def test_gp_joint_value_gradient_curvature_shape_update():
    x = torch.tensor([[0.2], [0.8]], dtype=torch.double)
    y = x.square()
    model = SingleTaskGP(
        differential_inputs(x, 0),
        y,
        train_Yvar=torch.full_like(y, 0.01),
        covar_module=ScaleKernel(DirectionalDerivativeRBFKernel(1)),
        mean_module=ZeroMean(),
        outcome_transform=None,
    )
    grid = x.new_tensor([[0.3], [0.6]])
    direction = x.new_ones(1)
    rows = torch.cat(
        [
            differential_inputs(grid, 0),
            differential_inputs(grid, 1, direction),
            differential_inputs(grid, 2, direction),
        ]
    )
    with torch.no_grad():
        posterior = model.posterior(rows)
        mean = posterior.mean.squeeze(-1)
        cov = posterior.distribution.covariance_matrix
        lower = mean.new_zeros(6)
        updated, variance = condition_gaussian_inequalities(
            mean, cov, lower, indices=(0, 1, 2, 3, 4, 5), softness=0.1
        )
    assert torch.isfinite(updated).all()
    assert torch.linalg.eigvalsh(variance).min() >= -1e-9
    assert (variance.diagonal() <= cov.diagonal() + 1e-9).all()
    # Joint approximation retains cross-covariance, not independent clipping.
    assert variance[0, 2].abs() > 0


def test_nonlinear_constraint_linearization():
    point = torch.tensor([2.0, 3.0], dtype=torch.double)
    value, gradient = linearize_scalar_constraint(lambda x: x[0] * x[1] - 4, point)
    torch.testing.assert_close(value, point.new_tensor(2.0))
    torch.testing.assert_close(gradient, point.new_tensor([3.0, 2.0]))
    delta = point.new_tensor([0.01, -0.02])
    exact = (point[0] + delta[0]) * (point[1] + delta[1]) - 4
    torch.testing.assert_close(exact - value - gradient @ delta, delta.prod())
