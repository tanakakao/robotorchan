"""Linear operator covariance, physical mean and boundary-value inference."""

import pytest
import torch
from gpytorch.kernels import ScaleKernel
from gpytorch.means import ZeroMean

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    DifferentialPhysicsMean,
    DirectionalDerivativeRBFKernel,
    LinearOperatorKernel,
    LinearOperatorMean,
    differential_inputs,
    linear_operator_inputs,
)


def _rows(x):
    direction = x.new_ones(1)
    points = torch.stack([differential_inputs(x, 0), differential_inputs(x, 2, direction)], -2)
    return points


def test_operator_covariance_matches_explicit_contraction():
    x = torch.linspace(0.1, 0.9, 4, dtype=torch.double).unsqueeze(-1)
    points = _rows(x)
    weights = x.new_tensor([2.0, -1.0]).expand(4, 2)
    packed = linear_operator_inputs(points, weights)
    base = DirectionalDerivativeRBFKernel(1).double()
    kernel = LinearOperatorKernel(base, terms=2, feature_dim=3)
    full = base(points.flatten(0, 1)).to_dense()
    transform = torch.zeros(4, 8, dtype=x.dtype)
    for i in range(4):
        transform[i, 2 * i : 2 * i + 2] = weights[i]
    expected = transform @ full @ transform.T
    actual = kernel(packed).to_dense()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kernel(packed, diag=True), expected.diagonal())
    torch.testing.assert_close(kernel(packed[:2], packed[2:]).to_dense(), expected[:2, 2:])
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    batch = packed.expand(2, -1, -1)
    torch.testing.assert_close(kernel(batch).to_dense(), expected.expand(2, -1, -1))
    actual.sum().backward()
    assert torch.isfinite(base.base_kernel.raw_lengthscale.grad).all()


def test_operator_physical_mean_and_validation():
    x = torch.linspace(0.1, 0.9, 4, dtype=torch.double).unsqueeze(-1)
    points = _rows(x)
    weights = x.new_tensor([2.0, -1.0]).expand(4, 2)
    packed = linear_operator_inputs(points, weights)
    base = DifferentialPhysicsMean(lambda u: u[..., 0].square(), spatial_dim=1, directional=True)
    mean = LinearOperatorMean(base, terms=2, feature_dim=3)
    torch.testing.assert_close(mean(packed), 2 * x.squeeze(-1).square() - 2)
    with pytest.raises(ValueError, match="nonzero weight"):
        linear_operator_inputs(points, torch.zeros_like(weights))
    with pytest.raises(ValueError, match="Weights must match"):
        linear_operator_inputs(points, weights[:, :1])


def test_poisson_boundary_and_residual_observations():
    # Solve -f''=2 on [0,1] with f(0)=f(1)=0 via noisy virtual observations.
    x = torch.linspace(0, 1, 7, dtype=torch.double).unsqueeze(-1)
    points = _rows(x)
    weights = x.new_tensor([0.0, -1.0]).expand(7, 2).clone()
    weights[[0, -1]] = x.new_tensor([1.0, 0.0])
    train_x = linear_operator_inputs(points, weights)
    y = torch.full_like(x, 2.0)
    y[[0, -1]] = 0
    kernel = LinearOperatorKernel(DirectionalDerivativeRBFKernel(1), terms=2, feature_dim=3)
    model = SingleTaskGP(
        train_x,
        y,
        train_Yvar=torch.full_like(y, 1e-5),
        covar_module=ScaleKernel(kernel),
        mean_module=ZeroMean(),
        outcome_transform=None,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 10}})
    query = linear_operator_inputs(points, x.new_tensor([1.0, 0.0]).expand(7, 2))
    prediction = model.posterior(query)
    assert torch.isfinite(prediction.mean).all()
    assert (prediction.mean[[0, -1]].abs() < 0.01).all()
    assert (model.posterior(train_x).mean - y).abs().max() < 0.05
