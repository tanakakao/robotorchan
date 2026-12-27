"""Joint curve posterior contracts for correlated tasks and observation updates."""

import pytest
import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.sampling.get_sampler import get_sampler
from botorch.sampling.normal import IIDNormalSampler, SobolQMCNormalSampler
from gpytorch.distributions import MultitaskMultivariateNormal

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    coordinate_posterior,
    curve_covariance,
    make_functional_output_gp,
)
from robotorchan.models import KroneckerMultiTaskGP


@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("q", [1, 3])
def test_correlated_dense_and_mc(interleaved, q):
    t = torch.linspace(0, 1, 5, dtype=torch.double)
    basis = FunctionalBasis(t, torch.stack((1 - t, t), -1), t.square())
    mean = torch.arange(4 * q, dtype=t.dtype).reshape(2, q, 2) / 7
    cross = t.new_tensor([[1.0, 0.65], [0.65, 1.5]])
    design = 0.4 + 0.6 * torch.eye(q, dtype=t.dtype)
    canonical = torch.kron(design, cross)
    raw = canonical if interleaved else torch.kron(cross, design)
    latent = GPyTorchPosterior(
        MultitaskMultivariateNormal(mean, raw.expand(2, -1, -1), interleaved=interleaved)
    )
    p = basis.restore_posterior(latent)
    decoder = torch.kron(torch.eye(q, dtype=t.dtype), basis.matrix)
    expected = (decoder @ canonical @ decoder.T).expand(2, -1, -1)
    torch.testing.assert_close(curve_covariance(p), expected)
    torch.testing.assert_close(p.variance, expected.diagonal(dim1=-2, dim2=-1).reshape(2, q, 5))
    assert torch.linalg.eigvalsh(expected).min() > -1e-12
    torch.testing.assert_close(p.mean, mean @ basis.matrix.T + t.square())
    sampler = SobolQMCNormalSampler(torch.Size([4096]), seed=17)
    draws = sampler(p)
    assert draws.shape == (4096, 2, q, 5)
    torch.testing.assert_close(draws, sampler(p), rtol=0, atol=0)
    torch.testing.assert_close(draws.mean(0), p.mean, atol=0.003, rtol=0)
    torch.testing.assert_close(torch.cov(draws[:, 0].flatten(1).T), expected[0], atol=0.012, rtol=0)
    base = sampler.base_samples.expand(4096, *p.base_sample_shape)
    reference = latent.rsample_from_base_samples(torch.Size([4096]), base)
    torch.testing.assert_close(draws, basis.inverse_transform(reference))


def test_basis_condition_and_fantasize():
    x = torch.linspace(0, 1, 7, dtype=torch.double)[:, None]
    t = torch.linspace(0, 1, 9, dtype=x.dtype)
    y = x * (1 - t) + x.square() * t
    basis = FunctionalBasis.piecewise_linear(t, t[[0, -1]])
    gp = make_functional_output_gp(x, FunctionalData(t, y), basis=basis)
    z = x.new_tensor([[0.25], [0.42]], requires_grad=True)
    p = gp.posterior(z)
    cov = curve_covariance(p)
    torch.testing.assert_close(cov.diagonal(), p.variance.flatten())
    assert cov[:9, 9:].abs().max() > 0
    torch.testing.assert_close(
        curve_covariance(gp.posterior(z, observation_noise=True)).diagonal(),
        gp.posterior(z, observation_noise=True).variance.flatten(),
    )
    auto = get_sampler(p, sample_shape=torch.Size([8]), seed=7)
    assert auto(p).shape == (8, 2, 9)
    sampler = IIDNormalSampler(torch.Size([4]), seed=21)
    (grad,) = torch.autograd.grad(sampler(p).sum(), z)
    assert torch.isfinite(grad).all()
    updated = gp.condition_on_observations(z[:1].detach(), p.mean[:1].detach())
    assert updated.posterior(z).variance.sum() < p.variance.sum()
    fantasy = gp.fantasize(z[:1].detach(), sampler=sampler)
    assert fantasy.posterior(z).mean.shape == (4, 2, 9)


def test_coordinate_condition_matches_schur_and_fantasy():
    x = torch.linspace(0, 1, 5, dtype=torch.double)[:, None]
    t = x.new_tensor([0, 0.5, 1])
    gp = make_functional_output_gp(x, FunctionalData(t, x + t.square()))
    z = x.new_tensor([[0.38], [0.65]])
    nodes = x.new_tensor([0.25, 0.75])
    p = coordinate_posterior(gp, z, nodes)
    k = curve_covariance(p)
    point = x.new_tensor([[0.38, 0.25]])
    observed = gp.posterior(point, observation_noise=True)
    updated = gp.condition_on_observations(point, observed.mean)
    post = coordinate_posterior(updated, z, nodes)
    expected = k - k[:, :1] @ k[:1, :] / observed.variance
    torch.testing.assert_close(curve_covariance(post), expected, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(post.mean, p.mean)
    sampler = SobolQMCNormalSampler(torch.Size([4]), seed=23)
    fantasy = gp.fantasize(point, sampler=sampler)
    assert coordinate_posterior(fantasy, z, nodes).mean.shape == (4, 2, 2)


def test_kronecker_noise_and_residual_separation():
    x = torch.linspace(0, 1, 7, dtype=torch.double)[:, None]
    t = x.new_tensor([0, 0.5, 1])
    basis = FunctionalBasis.piecewise_linear(t, t[[0, -1]])
    scores = torch.cat((x, x.square()), -1)
    gp = KroneckerMultiTaskGP(x, scores, posterior_mode="exact")
    z = x.new_tensor([[0.25], [0.42]])
    p = basis.restore_posterior(gp.posterior(z))
    latent = curve_covariance(p)
    residual = torch.ones_like(latent) * 0.02
    noise = torch.ones_like(p.mean) * 0.03
    total = curve_covariance(p, residual_covariance=residual, observation_variance=noise)
    torch.testing.assert_close(total, latent + residual + torch.diag(noise.flatten()))
    torch.testing.assert_close(p.variance.flatten(), latent.diagonal())
    torch.testing.assert_close(curve_covariance(p), latent)
    with pytest.raises(ValueError):
        curve_covariance(p, residual_covariance=-residual)
    with pytest.raises(ValueError):
        curve_covariance(p, observation_variance=-noise)
    with pytest.raises(NotImplementedError):
        basis.restore_posterior(KroneckerMultiTaskGP(x, scores).posterior(z))
