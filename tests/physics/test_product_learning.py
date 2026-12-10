"""Analytic likelihood and composed latent variational learning."""

import math

import pytest
import torch
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.means import ZeroMean

from robotorchan.models import SingleTaskVariationalGP
from robotorchan.physics import (
    PhysicsMean,
    multiply_correction_samples,
    product_expected_log_likelihood,
)


def test_product_expected_log_likelihood_exact_moments():
    g = torch.tensor([2.0, 3.0], dtype=torch.double, requires_grad=True)
    d = torch.tensor([0.1, -0.2], dtype=g.dtype, requires_grad=True)
    vg = torch.full_like(g, 0.2)
    vd = torch.full_like(g, 0.1)
    y = torch.tensor([2.5, 2.0], dtype=g.dtype)
    noise = y.new_tensor(0.3)
    value = product_expected_log_likelihood(y, g, vg, d, vd, noise)
    gen = torch.Generator().manual_seed(42)
    gs = g.detach() + vg.sqrt() * torch.randn(80000, 2, generator=gen, dtype=g.dtype)
    ds = d.detach() + vd.sqrt() * torch.randn(80000, 2, generator=gen, dtype=g.dtype)
    logp = -0.5 * (math.log(2 * math.pi * noise.item()) + (y - gs * (1 + ds)).square() / noise)
    torch.testing.assert_close(value, logp.mean(0), rtol=0, atol=0.06)
    assert all(torch.isfinite(v).all() for v in torch.autograd.grad(value.sum(), (g, d)))
    with pytest.raises(ValueError):
        product_expected_log_likelihood(y, g, -vg, d, vd, noise)


def test_product_variational_objective_updates_existing_latent_gps():
    torch.manual_seed(21)
    x = torch.linspace(0.1, 0.9, 8, dtype=torch.double).unsqueeze(-1)
    y = (1 + x[:, 0]) * 1.2
    g = SingleTaskVariationalGP(
        x,
        mean_module=PhysicsMean(lambda u: 1 + u[..., 0]),
        covar_module=ScaleKernel(RBFKernel()),
        inducing_points=4,
    )
    d = SingleTaskVariationalGP(
        x, mean_module=ZeroMean(), covar_module=ScaleKernel(RBFKernel()), inducing_points=4
    )
    g.train()
    d.train()
    # Use the underlying GP modules, not observation likelihoods.
    opt = torch.optim.Adam(list(g.model.parameters()) + list(d.model.parameters()), lr=0.03)
    noise = x.new_tensor(0.1)

    def loss():
        pg, pd = g.model(x), d.model(x)
        ll = product_expected_log_likelihood(y, pg.mean, pg.variance, pd.mean, pd.variance, noise)
        kl = g.model.variational_strategy.kl_divergence()
        kl = kl + d.model.variational_strategy.kl_divergence()
        return -ll.mean() + kl / len(x)

    initial = loss().detach()
    for _ in range(20):
        opt.zero_grad()
        objective = loss()
        objective.backward()
        opt.step()
    final = loss().detach()
    assert torch.isfinite(final)
    assert final < initial

    g.eval()
    d.eval()
    query = torch.linspace(0.1, 1.0, 12, dtype=x.dtype).unsqueeze(-1)
    with torch.no_grad():
        pg, pd = g.model(query), d.model(query)
        shape = torch.Size([64])
        draws = multiply_correction_samples(pg.rsample(shape), pd.rsample(shape))
    assert draws.shape == (64, 12)
    assert torch.isfinite(draws).all()
