"""Local ODE/PDE coefficients and physical boundary contracts."""

import pytest
import torch
from gpytorch.kernels import ScaleKernel
from gpytorch.means import ZeroMean

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    AffinePhysicsCoordinates,
    DifferentialPhysicsMean,
    DirectionalDerivativeRBFKernel,
    LinearOperatorKernel,
    LinearOperatorMean,
    local_operator_inputs,
    local_operator_targets,
    robin_operator_inputs,
)


def _mean(x, law, coordinates=None):
    d = x.shape[-1]
    base = DifferentialPhysicsMean(law, spatial_dim=d, directional=True, coordinates=coordinates)
    return LinearOperatorMean(base, terms=1 + d + d * (d + 1) // 2, feature_dim=3 * d + 1)


def test_variable_coefficient_ode_and_boundary():
    x = torch.linspace(0.1, 0.9, 5, dtype=torch.double).unsqueeze(-1)
    mean = _mean(x, lambda u: u[..., 0].square())
    a = local_operator_inputs(x, value=2.0, gradient=x, hessian=x.new_tensor([[3.0]]))
    torch.testing.assert_close(mean(a), 4 * x.squeeze(-1).square() + 6)
    robin = robin_operator_inputs(x, x.new_tensor([-1.0]), alpha=2, beta=3)
    torch.testing.assert_close(mean(robin), 2 * x.squeeze(-1).square() - 6 * x.squeeze(-1))
    with pytest.raises(ValueError, match="unit vectors"):
        robin_operator_inputs(x, x.new_tensor([2.0]))


def test_heat_helmholtz_and_mixed_pde():
    # Spatial coordinate x and time t; f=x^2+2t satisfies f_t-f_xx=0.
    x = torch.tensor([[0.2, 0.3], [0.7, 0.8]], dtype=torch.double)
    mean = _mean(x, lambda u: u[..., 0].square() + 2 * u[..., 1])
    heat = local_operator_inputs(
        x, gradient=x.new_tensor([0.0, 1.0]), hessian=x.new_tensor([[-1.0, 0.0], [0.0, 0.0]])
    )
    torch.testing.assert_close(mean(heat), x.new_zeros(2))
    helmholtz = local_operator_inputs(x, value=4.0, hessian=torch.eye(2, dtype=x.dtype))
    torch.testing.assert_close(mean(helmholtz), 4 * (x[:, 0].square() + 2 * x[:, 1]) + 2)
    mixed = local_operator_inputs(x, hessian=x.new_tensor([[0.0, 2.0], [3.0, 0.0]]))
    mixed_mean = _mean(x, lambda u: u[..., 0] * u[..., 1])
    torch.testing.assert_close(mixed_mean(mixed), x.new_full((2,), 5.0))


def test_local_operator_physical_scaling():
    x = torch.tensor([[0.2], [0.7]], dtype=torch.double)
    coords = AffinePhysicsCoordinates(
        input_offset=1.0, input_scale=2.0, output_offset=3.0, output_scale=4.0
    )
    u = coords.to_physical_inputs(x)
    c = x.squeeze(-1) + 1
    mean = _mean(x, lambda p: p[..., 0].square(), coords)
    row = local_operator_inputs(x, value=c, gradient=x.new_tensor([2.0]))
    y = c[:, None] * u.square() + 4 * u
    target, var = local_operator_targets(y, c, coords, torch.full_like(y, 0.16))
    torch.testing.assert_close(mean(row), target.squeeze(-1))
    torch.testing.assert_close(var, torch.full_like(y, 0.01))


def test_mixed_boundary_ode_posterior():
    # f''=2, f(0)=0, f'(1)=2; the analytic solution is x^2.
    x = torch.linspace(0, 1, 7, dtype=torch.double).unsqueeze(-1)
    residual = local_operator_inputs(x[1:-1], hessian=x.new_tensor([[1.0]]))
    left = local_operator_inputs(x[:1], value=1.0)
    right = robin_operator_inputs(x[-1:], x.new_ones(1), alpha=0, beta=1)
    train_x = torch.cat([left, residual, right])
    y = torch.cat([x.new_zeros((1, 1)), x.new_full((6, 1), 2.0)])
    kernel = LinearOperatorKernel(DirectionalDerivativeRBFKernel(1), terms=3, feature_dim=4)
    model = SingleTaskGP(
        train_x,
        y,
        train_Yvar=torch.full_like(y, 1e-5),
        covar_module=ScaleKernel(kernel),
        mean_module=ZeroMean(),
        outcome_transform=None,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 10}})
    posterior = model.posterior(local_operator_inputs(x, value=1.0))
    assert torch.isfinite(posterior.mean).all()
    assert (posterior.mean - x.square()).abs().max() < 0.1
    assert (model.posterior(train_x).mean - y).abs().max() < 0.05
