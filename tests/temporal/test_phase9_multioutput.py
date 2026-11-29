"""Multichannel colored errors, censored LMC and uncertain-input acquisition."""

import torch
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf, optimize_acqf_mixed
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning

from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.models.temporal import (
    CensoredSingleTaskGP,
    LongFormatMultiOutputGP,
    MultiOutputColoredNoiseStateSpaceGP,
    ScenarioMomentGP,
)
from robotorchan.temporal import make_lmc_kernel, make_temporal_kernel, scenario_predictive_moments


def test_multichannel_colored_noise_and_scenario_candidates():
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    y = torch.cat((torch.sin(4 * t), torch.cos(4 * t)), dim=-1)
    y[2, 0] = float("nan")
    model = MultiOutputColoredNoiseStateSpaceGP(
        t,
        y,
        error_lengthscales=t.new_tensor([0.1]),
        error_mixing=t.new_tensor([[0.2], [-0.3]]),
        error_nus=(0.5,),
        learn_error=True,
    )
    before = model.log_likelihood().detach()
    model.fit(steps=4)
    assert model.log_likelihood() >= before - 1e-8
    query = t.new_tensor([[[0.2], [1.2]], [[1.1], [1.3]]])
    p = model.component_posterior(query)
    assert p.mean.shape == (2, 2, 4)
    latent = model.posterior(query)
    noisy = model.posterior(query, observation_noise=True)
    torch.testing.assert_close(latent.mean, p.mean[..., :2])
    torch.testing.assert_close(noisy.mean, p.mean[..., :2] + p.mean[..., 2:])
    transform = t.new_tensor([[1, 0, 1, 0], [0, 1, 0, 1]])
    A = torch.kron(torch.eye(2, dtype=t.dtype), transform)
    expected = A @ p.distribution.covariance_matrix @ A.T
    expected = expected + torch.diag(model.noise_variance.repeat(2))
    torch.testing.assert_close(noisy.distribution.covariance_matrix, expected)
    offsets = t.new_tensor([[-0.02], [0.02]])
    view = ScenarioMomentGP(model, offsets, covariance_layout="point_major")
    mean, cov = scenario_predictive_moments(
        model, torch.stack([query + o for o in offsets]), covariance_layout="point_major"
    )
    torch.testing.assert_close(view.posterior(query).mean, mean)
    torch.testing.assert_close(view.posterior(query).distribution.covariance_matrix, cov)
    candidate, value = optimize_acqf(
        qPosteriorVariance(view, output_index=0),
        t.new_tensor([[1.05], [1.4]]),
        q=2,
        num_restarts=2,
        raw_samples=8,
        options={"maxiter": 4},
    )
    assert candidate.shape == (2, 1)
    assert torch.isfinite(value)


def test_censored_mixed_and_lmc_multiobjective():
    torch.manual_seed(99)
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    X = torch.cat((t, (torch.arange(8) % 2).to(t)[:, None]), dim=-1)
    y = torch.sin(4 * t)
    lower, upper = y.clone(), y.clone()
    upper[y > 0.6] = float("inf")
    lower[y > 0.6] = 0.6
    mixed = CensoredSingleTaskGP(X, lower, upper, noise_scale=0.1, cat_dims=[1], num_inducing=5)
    mixed.fit(steps=4)
    candidate, value = optimize_acqf_mixed(
        qPosteriorVariance(mixed),
        X.new_tensor([[1.01, 0], [1.4, 1]]),
        q=2,
        num_restarts=2,
        raw_samples=8,
        fixed_features_list=[{1: 0}, {1: 1}],
        options={"maxiter": 4},
    )
    assert ((candidate[:, 1] == 0) | (candidate[:, 1] == 1)).all()
    assert torch.isfinite(value)
    long_X = torch.cat((t.repeat_interleave(2, 0), t.new_tensor([0, 1]).repeat(8)[:, None]), -1)
    outcomes = torch.cat((y, torch.cos(4 * t)), -1)
    lower = outcomes.flatten()[:, None]
    upper = lower.clone()
    upper[lower > 0.7] = float("inf")
    lower = lower.clamp_max(0.7)
    kernel = make_lmc_kernel(
        [make_temporal_kernel("matern"), make_temporal_kernel("rbf")],
        num_tasks=2,
        task_dim=1,
    ).double()
    scalar = CensoredSingleTaskGP(
        long_X, lower, upper, noise_scale=0.1, covar_module=kernel, num_inducing=6
    )
    scalar.fit(steps=5)
    model = LongFormatMultiOutputGP(scalar, t.new_tensor([0, 1]))
    ref = t.new_tensor([-2, -2])
    exact = torch.isfinite(upper.reshape(8, 2)).all(-1)
    acq = qLogExpectedHypervolumeImprovement(
        model,
        ref_point=ref.tolist(),
        partitioning=NondominatedPartitioning(ref_point=ref, Y=outcomes[exact]),
        sampler=SobolQMCNormalSampler(torch.Size([8]), seed=99),
    )
    candidate, value = optimize_acqf(
        acq,
        t.new_tensor([[1.01], [1.4]]),
        q=2,
        num_restarts=2,
        raw_samples=8,
        options={"maxiter": 4},
    )
    assert candidate.shape == (2, 1)
    assert torch.isfinite(value)
