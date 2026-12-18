"""Directional differential covariance and gray-box mean consistency."""

import pytest
import torch
from gpytorch.kernels import ScaleKernel

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    AffinePhysicsCoordinates,
    DifferentialPhysicsMean,
    DirectionalDerivativeRBFKernel,
    PhysicalParameter,
    derivative_inputs,
    differential_inputs,
)


@pytest.mark.parametrize("p", [0, 1, 2])
@pytest.mark.parametrize("q", [0, 1, 2])
def test_directional_covariance_against_autograd(p, q):
    u = torch.tensor([[0.2, 0.4]], dtype=torch.double, requires_grad=True)
    v = torch.tensor([[0.6, 0.7]], dtype=torch.double, requires_grad=True)
    a, b = u.new_tensor([0.3, 0.8]), u.new_tensor([-0.5, 0.2])
    kernel = DirectionalDerivativeRBFKernel(2).double()
    kernel.base_kernel.lengthscale = u.new_tensor([0.4, 0.7])
    length = kernel.base_kernel.lengthscale
    expected = torch.exp(-0.5 * ((u - v) / length).square().sum())
    for _ in range(p):
        expected = (torch.autograd.grad(expected, u, create_graph=True)[0] * a).sum()
    for _ in range(q):
        expected = (torch.autograd.grad(expected, v, create_graph=True)[0] * b).sum()
    x = differential_inputs(u, p, a if p else None)
    y = differential_inputs(v, q, b if q else None)
    actual = kernel(x, y).to_dense().squeeze()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kernel(x, y, diag=True).squeeze(), expected)


def test_directional_covariance_psd_and_physical_scale():
    x = torch.tensor([[0.2, 0.4], [0.6, 0.8]], dtype=torch.double)
    a = x.new_tensor([0.3, 0.8])
    coords = AffinePhysicsCoordinates(input_scale=x.new_tensor([2.0, 4.0]))
    kernel = DirectionalDerivativeRBFKernel(2, coordinates=coords).double()
    q = torch.cat([differential_inputs(x, 0), differential_inputs(x, 2, a)])
    ref = torch.cat([differential_inputs(x, 0), differential_inputs(x, 2, a / coords.input_scale)])
    plain = DirectionalDerivativeRBFKernel(2).double()
    actual = kernel(q).to_dense()
    torch.testing.assert_close(actual, plain(ref).to_dense())
    torch.testing.assert_close(actual, actual.T)
    torch.testing.assert_close(kernel(q, diag=True), actual.diagonal())
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    batch = q.unsqueeze(0).expand(2, -1, -1)
    torch.testing.assert_close(kernel(batch).to_dense(), actual.expand(2, -1, -1))


def test_physical_mean_and_trainable_parameters():
    x = torch.tensor([[0.2], [0.6]], dtype=torch.double)
    coords = AffinePhysicsCoordinates(input_offset=1.0, input_scale=2.0, output_scale=4.0)

    class Law(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = PhysicalParameter(2.0, trainable=True)

        def forward(self, u):
            return self.parameter() * u[..., 0].square()

    law = Law()
    mean = DifferentialPhysicsMean(
        law,
        spatial_dim=1,
        directional=True,
        coordinates=coords,
    ).double()
    a = x.new_ones(1)
    q = torch.cat(
        [differential_inputs(x, 0), differential_inputs(x, 1, a), differential_inputs(x, 2, a)]
    )
    u = coords.to_physical_inputs(x).squeeze(-1)
    expected = torch.cat([0.5 * u.square(), u, torch.ones_like(u)])
    torch.testing.assert_close(mean(q), expected)
    with torch.no_grad():
        torch.testing.assert_close(mean(q), expected)
    assert torch.autograd.grad(mean(q).sum(), next(law.parameters()))[0].abs() > 0
    partial = DifferentialPhysicsMean(
        lambda u: u[..., 0].square(), spatial_dim=1, coordinates=coords
    )
    torch.testing.assert_close(partial(derivative_inputs(x, 1)), u / 2)


def test_second_directional_gp_fit():
    x = torch.tensor([[0.1], [0.4], [0.9]], dtype=torch.double)
    a = x.new_ones(1)
    q = torch.cat([differential_inputs(x, 0), differential_inputs(x[1:2], 2, a)])
    y = torch.cat([x.sin(), -x[1:2].sin()])
    model = SingleTaskGP(
        q,
        y,
        train_Yvar=torch.full_like(y, 1e-4),
        covar_module=ScaleKernel(DirectionalDerivativeRBFKernel(1)),
        mean_module=DifferentialPhysicsMean(
            lambda u: 0.8 * u[..., 0], spatial_dim=1, directional=True
        ),
        outcome_transform=None,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    query = x[:2].clone().requires_grad_()
    pred = model.posterior(differential_inputs(query, 0)).mean
    grad = torch.autograd.grad(pred.sum(), query, create_graph=True)[0]
    second = torch.autograd.grad(grad.sum(), query)[0]
    direct = model.posterior(differential_inputs(query.detach(), 2, a)).mean
    torch.testing.assert_close(second, direct, atol=1e-5, rtol=1e-5)
