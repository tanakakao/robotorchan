"""Exact multi-output state-space model and native candidate generation."""

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.acquisition.objective import ScalarizedPosteriorTransform
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning
from gpytorch.kernels import MaternKernel

from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.models.temporal import MultiOutputStateSpaceMaternGP


def test_model_historical_future_and_duplicate_queries_match_dense():
    t = torch.tensor([0.0, 0.15, 0.4, 0.7], dtype=torch.double)[:, None]
    y = t.new_tensor([[0.2, 0.3], [0.8, float("nan")], [0.1, 0.4], [0.5, -0.2]])
    model = MultiOutputStateSpaceMaternGP(
        t, y, lengthscales=t.new_tensor([0.4, 0.8]), mixing=t.new_tensor([[1, 0.2], [0.4, 1]])
    )

    def kernel(a, b):
        total = a.new_zeros(len(a) * 2, len(b) * 2)
        for r, nu in enumerate(model.nus):
            k = MaternKernel(nu=nu).double()
            k.lengthscale = model.lengthscales[r].detach()
            w = model.mixing[:, r]
            total = total + torch.kron(k(a, b).to_dense(), torch.outer(w, w))
        return total

    mask = torch.isfinite(y).flatten()
    K = kernel(t, t)[mask][:, mask]
    K = K + torch.diag(model.noise_variance.expand_as(y).flatten()[mask])
    target = (y - model.mean_constant).flatten()[mask]
    for query in (t.new_tensor([[0.8], [1.0]]), t.new_tensor([[0.5], [0.0], [0.5], [0.9]])):
        cross = kernel(query, t)[:, mask]
        mean = cross @ torch.linalg.solve(K, target) + model.mean_constant.repeat(len(query))
        cov = kernel(query, query) - cross @ torch.linalg.solve(K, cross.T)
        p = model.posterior(query)
        torch.testing.assert_close(p.mean.flatten(), mean, atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(p.distribution.covariance_matrix, cov, atol=1e-7, rtol=1e-7)
        subset = model.posterior(query, output_indices=[1])
        torch.testing.assert_close(subset.mean, p.mean[..., 1:])
        noisy = model.posterior(query, observation_noise=True)
        torch.testing.assert_close(
            noisy.variance - p.variance, model.noise_variance.expand_as(p.mean)
        )


def test_model_fit_and_bo_al_candidates():
    torch.manual_seed(85)
    t = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    y = torch.cat((torch.sin(5 * t), torch.cos(5 * t)), dim=-1)
    model = MultiOutputStateSpaceMaternGP(t, y)
    before = model.log_likelihood().detach()
    model.fit(steps=10)
    assert model.log_likelihood() >= before - 1e-8
    transform = ScalarizedPosteriorTransform(weights=t.new_tensor([0.7, 0.3]))
    bo = LogExpectedImprovement(model, best_f=0.5, posterior_transform=transform)
    al = qPosteriorVariance(model, output_index=0)
    for acq, q in ((bo, 1), (al, 2)):
        candidate, score = optimize_acqf(
            acq,
            t.new_tensor([[1.01], [1.5]]),
            q=q,
            num_restarts=2,
            raw_samples=8,
            options={"maxiter": 5},
        )
        assert candidate.shape == (q, 1)
        assert torch.isfinite(score)
    p = model.posterior(t.new_tensor([[[1.1], [1.2]], [[1.3], [1.4]]]))
    assert p.rsample(torch.Size([3])).shape == (3, 2, 2, 2)


def test_shared_temporal_scale_preserves_spatial_separability_after_fit():
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    y = torch.cat((torch.sin(4 * t), torch.cos(4 * t)), dim=-1)
    B = t.new_tensor([[1.0, 0.6], [0.6, 1.2]])
    mixing = torch.linalg.cholesky(B)
    model = MultiOutputStateSpaceMaternGP(
        t,
        y,
        nus=(1.5, 1.5),
        mixing=mixing,
        learn_mixing=False,
        shared_lengthscale=True,
        lengthscales=t.new_tensor([0.4]),
        train_Yvar=torch.full_like(y, 0.05),
    )
    model.fit(steps=6)
    assert model.log_lengthscales.numel() == 1
    torch.testing.assert_close(model.lengthscales[0], model.lengthscales[1])
    torch.testing.assert_close(model.mixing, mixing)
    system = model.state_space()
    dt = t.new_tensor(0.3)
    A, _ = system.discretize(dt)
    k = MaternKernel(nu=1.5).double()
    k.lengthscale = model.lengthscales[0].detach()
    expected = B * k(t.new_zeros((1, 1)), dt.reshape(1, 1)).to_dense().squeeze()
    torch.testing.assert_close(system.H @ A @ system.P_inf @ system.H.T, expected)
    with pytest.raises(ValueError, match="identical"):
        MultiOutputStateSpaceMaternGP(t, y, shared_lengthscale=True)
    query = t.new_tensor([[1.1], [1.2]])
    latent = model.posterior(query)
    with pytest.raises(ValueError, match="explicit"):
        model.posterior(query, observation_noise=True)
    noisy = model.posterior(query, observation_noise=torch.full_like(latent.mean, 0.02))
    torch.testing.assert_close(noisy.variance - latent.variance, torch.full_like(latent.mean, 0.02))
    ref = t.new_tensor([-1.2, -1.2])
    acq = qLogExpectedHypervolumeImprovement(
        model,
        ref_point=ref.tolist(),
        partitioning=NondominatedPartitioning(ref_point=ref, Y=y),
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=86),
    )
    candidate, score = optimize_acqf(
        acq,
        t.new_tensor([[1.01], [1.4]]),
        q=2,
        num_restarts=2,
        raw_samples=8,
        options={"maxiter": 5},
    )
    assert candidate.shape == (2, 1)
    assert torch.isfinite(score)
