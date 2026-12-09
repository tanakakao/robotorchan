"""Analytic gray-box covariance, gradients and native GP integration."""

import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from gpytorch.kernels import RBFKernel

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    AffinePhysicalLaw,
    AffinePhysicsCoordinates,
    ModulatedResidualKernel,
    PhysicalCovarianceKernel,
    PhysicalParameter,
    PhysicsMean,
)


def test_affine_and_input_dependent_physical_law():
    x = torch.tensor([[[1.0], [2.0]]], dtype=torch.double, requires_grad=True)
    scale = PhysicalParameter(2.0, trainable=True, lower=0.0)
    law = AffinePhysicalLaw(lambda u: u[..., 0], scale=scale, offset=3.0).double()
    torch.testing.assert_close(law(x), 2 * x[..., 0] + 3)
    law(x).sum().backward()
    assert scale.raw_value.grad is not None
    dynamic = AffinePhysicalLaw(
        lambda u: u[..., 0], scale=lambda u: u[..., 0], offset=lambda u: -u[..., 0]
    )
    torch.testing.assert_close(dynamic(x), x[..., 0].square() - x[..., 0])


def test_modulated_covariance_full_diag_and_psd():
    x = torch.tensor([[-1.0], [0.0], [2.0]], dtype=torch.double, requires_grad=True)
    base = RBFKernel().double()
    kernel = ModulatedResidualKernel(base, lambda u: u[..., 0]).double()
    expected = base(x).to_dense() * x * x.transpose(-1, -2)
    actual = kernel(x).to_dense()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kernel(x, diag=True), expected.diagonal())
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    assert torch.isfinite(torch.autograd.grad(actual.sum(), x)[0]).all()
    torch.testing.assert_close(kernel(x, x[:2]).to_dense(), expected[:, :2])


def linear_physical_covariance(u1, u2, *, diag=False):
    if diag:
        return u1[..., 0] * u2[..., 0]
    return u1[..., :1] @ u2[..., :1].transpose(-1, -2)


def test_physical_covariance_scaling_and_independence():
    x = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.double)
    coords = AffinePhysicsCoordinates(input_offset=10.0, input_scale=2.0, output_scale=5.0)
    kernel = PhysicalCovarianceKernel(linear_physical_covariance, coordinates=coords)
    u = 10.0 + 2.0 * x
    expected = u @ u.T / 25.0
    torch.testing.assert_close(kernel(x).to_dense(), expected)
    torch.testing.assert_close(kernel(x, diag=True), expected.diagonal())
    residual = RBFKernel().double()
    torch.testing.assert_close(
        (kernel + residual)(x).to_dense(), expected + residual(x).to_dense()
    )
    with pytest.raises(ValueError, match="shape"):
        PhysicalCovarianceKernel(lambda a, b, **kw: a)(x).to_dense()


def test_multiplicative_residual_gp_and_acquisition():
    x = torch.linspace(0.1, 1.0, 6, dtype=torch.double).unsqueeze(-1)

    def physical(u):
        return 1.0 + u[..., 0]

    y = physical(x).unsqueeze(-1)
    model = SingleTaskGP(
        x,
        y,
        mean_module=PhysicsMean(physical),
        covar_module=ModulatedResidualKernel(RBFKernel(), physical),
        outcome_transform=None,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    query = torch.tensor([[[0.4], [0.8]]], dtype=torch.double, requires_grad=True)
    posterior = model.posterior(query)
    torch.testing.assert_close(posterior.mean, physical(query).unsqueeze(-1))
    assert torch.isfinite(posterior.variance).all()
    acq = qLogExpectedImprovement(model=model, best_f=y.max())
    assert torch.isfinite(torch.autograd.grad(acq(query).sum(), query)[0]).all()
