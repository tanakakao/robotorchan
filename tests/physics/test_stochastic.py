"""Shared latent covariance and product moment contracts."""

import pytest
import torch
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import RBFKernel

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    AffinePhysicsCoordinates,
    PhysicsMean,
    SharedLatentResidualKernel,
    independent_product_moments,
    multiply_correction_samples,
)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_shared_latent_covariance(sign):
    x = torch.tensor([[0.1], [0.5], [0.9]], dtype=torch.double, requires_grad=True)
    coordinates = AffinePhysicsCoordinates(input_offset=2.0, output_scale=3.0)
    base = RBFKernel().double()
    kernel = SharedLatentResidualKernel(
        base,
        lambda u: u[..., 0],
        lambda u: sign * torch.ones_like(u[..., 0]),
        coordinates=coordinates,
    )
    a = x + 2.0
    b = torch.full_like(a, sign)
    k = base(x).to_dense()
    expected = (a @ a.T + b @ b.T + a @ b.T + b @ a.T) * k / 9.0
    actual = kernel(x).to_dense()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kernel(x, diag=True), expected.diagonal())
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    assert torch.isfinite(torch.autograd.grad(actual.sum(), x)[0]).all()


def test_shared_latent_native_conditioning_and_fantasy():
    x = torch.linspace(0.1, 0.9, 6, dtype=torch.double).unsqueeze(-1)
    y = 1 + x
    kernel = SharedLatentResidualKernel(
        RBFKernel(), lambda u: u[..., 0], lambda u: -0.5 * u[..., 0]
    )
    model = SingleTaskGP(
        x,
        y,
        mean_module=PhysicsMean(lambda u: 1 + u[..., 0]),
        covar_module=kernel + RBFKernel(),
        outcome_transform=None,
    )
    model.eval()
    query = x[:2]
    torch.testing.assert_close(model.posterior(query).mean, 1 + query)
    updated = model.condition_on_observations(query, 1 + query)
    torch.testing.assert_close(updated.posterior(query).mean, 1 + query)
    fantasy = model.fantasize(query, SobolQMCNormalSampler(torch.Size([3]), seed=7))
    assert fantasy.posterior(query).mean.shape == (3, 2, 1)
    assert torch.isfinite(fantasy.posterior(query).variance).all()


def test_independent_product_moments_and_joint_samples():
    g = torch.tensor([2.0, 3.0], dtype=torch.double)
    d = torch.tensor([0.1, -0.2], dtype=torch.double)
    kg = torch.tensor([[0.4, 0.15], [0.15, 0.5]], dtype=torch.double)
    kd = torch.tensor([[0.2, -0.05], [-0.05, 0.3]], dtype=torch.double)
    mean, cov = independent_product_moments(g, kg, d, kd)
    torch.testing.assert_close(mean, g * (1 + d))
    torch.testing.assert_close(cov[0, 1], kg[0, 1] * (1.1 * 0.8 - 0.05) - 0.3)
    assert torch.linalg.eigvalsh(cov).min() >= -1e-10
    generator = torch.Generator().manual_seed(42)
    gs = g + torch.randn(60000, 2, generator=generator, dtype=g.dtype) @ torch.linalg.cholesky(kg).T
    ds = d + torch.randn(60000, 2, generator=generator, dtype=d.dtype) @ torch.linalg.cholesky(kd).T
    draws = multiply_correction_samples(gs, ds)
    torch.testing.assert_close(draws.mean(0), mean, atol=0.04, rtol=0)
    torch.testing.assert_close(draws.T.cov(), cov, atol=0.08, rtol=0)
    with pytest.raises(ValueError):
        independent_product_moments(g, kg, d, kd[:1])
    with pytest.raises(ValueError):
        multiply_correction_samples(gs, ds[:1])


def test_product_moments_deterministic_limit_and_batch():
    g = torch.tensor([[2.0, 3.0], [1.0, -1.0]], dtype=torch.double, requires_grad=True)
    d = torch.zeros_like(g)
    kg = torch.zeros(2, 2, 2, dtype=g.dtype)
    kd = torch.eye(2, dtype=g.dtype).expand(2, 2, 2)
    mean, cov = independent_product_moments(g, kg, d, kd)
    torch.testing.assert_close(mean, g)
    torch.testing.assert_close(cov.diagonal(dim1=-2, dim2=-1), g.square())
    assert torch.isfinite(torch.autograd.grad(cov.sum(), g)[0]).all()
