"""Sampling-contract tests for Kronecker multi-task models."""

import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.optim import optimize_acqf
from botorch.sampling.normal import IIDNormalSampler, SobolQMCNormalSampler

from robotorchan.models.standard.multitask import KroneckerMultiTaskGP, MixedKroneckerMultiTaskGP
from robotorchan.models.structured.latent_kronecker import LatentKroneckerGP


def _make_kronecker_model() -> KroneckerMultiTaskGP:
    train_x = torch.linspace(0.0, 1.0, 10, dtype=torch.double).unsqueeze(-1)
    train_y = torch.cat(
        [
            torch.sin(train_x * 3.0),
            0.7 * torch.sin(train_x * 3.0) + 0.3 * train_x,
        ],
        dim=-1,
    )
    return KroneckerMultiTaskGP(train_X=train_x, train_Y=train_y, rank=1)


@pytest.mark.parametrize("sampler_cls", [SobolQMCNormalSampler, IIDNormalSampler])
def test_kronecker_normal_sampler_preserves_joint_output_shape(sampler_cls) -> None:
    model = _make_kronecker_model()
    candidate = torch.tensor([[0.25], [0.75]], dtype=torch.double)
    posterior = model.posterior(candidate)
    samples = sampler_cls(torch.Size([32]), seed=123)(posterior)

    assert posterior.mean.shape == torch.Size([2, 2])
    assert samples.shape == torch.Size([32, 2, 2])
    assert samples.dtype == candidate.dtype
    assert samples.device == candidate.device
    assert torch.isfinite(samples).all()


def test_kronecker_iid_samples_preserve_joint_covariance() -> None:
    torch.manual_seed(17)
    model = _make_kronecker_model()
    candidate = torch.tensor([[0.5]], dtype=torch.double)
    posterior = model.posterior(candidate)
    covariance = posterior.distribution.covariance_matrix
    samples = IIDNormalSampler(torch.Size([8192]), seed=789)(posterior).squeeze(-2)
    empirical_covariance = torch.cov(samples.transpose(0, 1))

    torch.testing.assert_close(empirical_covariance, covariance, rtol=0.12, atol=0.01)


def test_kronecker_normal_sampler_preserves_candidate_gradient() -> None:
    model = _make_kronecker_model()
    candidate = torch.tensor([[0.3], [0.7]], dtype=torch.double, requires_grad=True)
    posterior = model.posterior(candidate)
    samples = SobolQMCNormalSampler(torch.Size([16]), seed=456)(posterior)
    gradient = torch.autograd.grad(samples.mean(), candidate)[0]

    assert gradient.shape == candidate.shape
    assert torch.isfinite(gradient).all()


def _make_latent_model() -> LatentKroneckerGP:
    train_x = torch.tensor([[0.1], [0.4], [0.7], [0.9]], dtype=torch.double)
    train_t = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.double)
    train_y = torch.sin(train_x * 2.0) + train_t.squeeze(-1)
    return LatentKroneckerGP(train_X=train_x, train_T=train_t, train_Y=train_y)


def test_latent_kronecker_native_posterior_rsample_shape_and_finite() -> None:
    model = _make_latent_model()
    model.eval()
    test_x = torch.tensor([[0.25], [0.75]], dtype=torch.double)
    test_t = torch.tensor([[0.25], [0.75]], dtype=torch.double)

    posterior = model.posterior(test_x, test_t)
    samples = posterior.rsample(torch.Size([16]))

    assert samples.shape == torch.Size([16, 2, 2])
    assert samples.dtype == test_x.dtype
    assert samples.device == test_x.device
    assert torch.isfinite(samples).all()


def test_latent_kronecker_native_sampling_preserves_candidate_gradient() -> None:
    model = _make_latent_model()
    model.eval()
    test_x = torch.tensor([[0.3], [0.7]], dtype=torch.double, requires_grad=True)
    test_t = torch.tensor([[0.25], [0.75]], dtype=torch.double)

    posterior = model.posterior(test_x, test_t)
    samples = posterior.rsample(torch.Size([8]))
    gradient = torch.autograd.grad(samples.mean(), test_x)[0]

    assert gradient.shape == test_x.shape
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("mixed", [False, True])
def test_exact_kronecker_posterior_matches_conditioning_reference(mixed):
    x = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    y = torch.cat((torch.sin(x * 3), torch.cos(x * 3)), dim=-1)
    if mixed:
        x = torch.cat((x, (torch.arange(6) % 2).to(x).unsqueeze(-1)), dim=-1)
        model = MixedKroneckerMultiTaskGP(x, y, cat_dims=[1], posterior_mode="exact")
    else:
        model = KroneckerMultiTaskGP(x, y, posterior_mode="exact")
    model.eval()
    query = x[[2, 4]].clone().requires_grad_(True)
    posterior = model.posterior(query)
    with torch.no_grad():
        train_prior = model.forward(x)
        observed = model.likelihood(train_prior)
        cross = model.covar_module(query, x).to_dense()
        query_prior = model.forward(query)
        noise_cov = observed.covariance_matrix
        delta = (y - train_prior.mean).reshape(-1, 1)
        mean = query_prior.mean.reshape(-1, 1) + cross @ torch.linalg.solve(noise_cov, delta)
        solved_cross = torch.linalg.solve(noise_cov, cross.mT)
        covariance = query_prior.covariance_matrix - cross @ solved_cross
    torch.testing.assert_close(posterior.mean, mean.reshape(2, 2), atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(
        posterior.distribution.covariance_matrix, covariance, atol=1e-7, rtol=1e-6
    )
    samples = SobolQMCNormalSampler(torch.Size([16]), seed=17)(posterior)
    assert samples.shape == (16, 2, 2)
    assert torch.isfinite(samples).all()
    gradient = torch.autograd.grad(samples.mean(), query)[0]
    assert torch.isfinite(gradient).all()
    noisy = model.posterior(query.detach(), observation_noise=True)
    assert (noisy.variance >= posterior.variance.detach()).all()


def test_exact_kronecker_native_logei_across_observed_points():
    x = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    y = torch.cat((torch.sin(x * 3), torch.cos(x * 3)), dim=-1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = KroneckerMultiTaskGP(x, y, posterior_mode="exact")
    weights = x.new_tensor([0.7, 0.3])
    acquisition = qLogExpectedImprovement(
        model=model,
        best_f=(y @ weights).max(),
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=17),
        objective=GenericMCObjective(lambda samples, X=None: samples @ weights),
    )
    probes = x[1:-1].unsqueeze(-2).clone().requires_grad_(True)
    values = acquisition(probes)
    assert torch.isfinite(values).all()
    assert torch.isfinite(torch.autograd.grad(values.sum(), probes)[0]).all()
    bounds = x.new_tensor([[0.1], [0.9]])
    candidate, value = optimize_acqf(
        acq_function=acquisition,
        bounds=bounds,
        q=1,
        num_restarts=2,
        raw_samples=16,
        options={"seed": 17},
    )
    assert (candidate >= bounds[0]).all()
    assert (candidate <= bounds[1]).all()
    assert torch.isfinite(value).all()


def test_kronecker_posterior_mode_is_explicit():
    model = _make_kronecker_model()
    assert model.posterior_mode == "native"
    with pytest.raises(ValueError, match="posterior_mode"):
        KroneckerMultiTaskGP(model.raw_train_X, model.raw_train_Y, posterior_mode="bad")
