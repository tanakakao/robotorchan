"""Robust causal filtering and independent replicate aggregation."""

import pytest
import torch
from botorch.optim import optimize_acqf

from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal import MultiOutputStateSpaceMaternGP
from robotorchan.temporal import (
    make_temporal_kernel,
    matern_state_space,
    multivariate_kalman_filter,
    robust_kalman_filter,
    temporal_replicates,
)


def test_robust_filter_downweights_outlier_and_is_causal():
    t = torch.linspace(0, 1, 11, dtype=torch.double)
    system = matern_state_space(t.new_tensor(0.5), t.new_tensor(1.0))
    y = t.new_zeros((len(t), 1))
    y[5] = 15
    y[7] = float("nan")
    noise = t.new_tensor(0.03)
    normal = multivariate_kalman_filter(system, t, y, noise)
    robust = robust_kalman_filter(system, t, y, noise)
    assert robust.weights[5] < 0.1
    assert robust.weights[7] == 1
    assert robust.kalman.filtered_mean[5, 0].abs() < normal.filtered_mean[5, 0].abs()
    prefix = robust_kalman_filter(system, t[:6], y[:6], noise)
    torch.testing.assert_close(prefix.kalman.filtered_mean, robust.kalman.filtered_mean[:6])
    torch.testing.assert_close(prefix.weights, robust.weights[:6])
    with pytest.raises(ValueError, match="innovation_df"):
        robust_kalman_filter(system, t, y, noise, df=2)


def test_replicates_keep_full_design_and_missing_channels():
    X = torch.tensor([[0, 0], [0, 0], [0, 1], [0.1, 0]], dtype=torch.double)
    Y = X.new_tensor([[1, 2], [3, float("nan")], [5, 6], [7, 8]])
    with pytest.raises(ValueError, match="singleton"):
        temporal_replicates(X, Y)
    data = temporal_replicates(X, Y, singleton_variance=0.4)
    assert data.X.shape == (3, 2)
    assert data.counts.tolist() == [[2, 1], [1, 1], [1, 1]]
    torch.testing.assert_close(data.Y[0], X.new_tensor([2, 2]))
    torch.testing.assert_close(data.Yvar[0], X.new_tensor([1, 0.4]))
    torch.testing.assert_close(data.X[data.inverse], X)


def test_replicate_temporal_gp_candidates():
    t = torch.linspace(0, 1, 7, dtype=torch.double)[:, None]
    X = t.repeat_interleave(3, dim=0)
    amplitude = 0.03 + 0.2 * X
    y = torch.sin(4 * X) + amplitude * X.new_tensor([-1, 0, 1]).repeat(7)[:, None]
    data = temporal_replicates(X, y)
    model = SingleTaskGP(
        data.X,
        data.Y,
        train_Yvar=data.Yvar,
        covar_module=make_temporal_kernel("matern").double(),
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    candidate, value = optimize_acqf(
        qPosteriorVariance(model),
        t.new_tensor([[1.01], [1.4]]),
        q=2,
        num_restarts=2,
        raw_samples=8,
        options={"maxiter": 5},
    )
    assert candidate.shape == (2, 1)
    assert torch.isfinite(value)
    assert data.replicate_variance[-1] > data.replicate_variance[0]


def test_multichannel_noise_factor_fit_and_observation_covariance():
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    y = torch.cat((torch.sin(4 * t), torch.cos(4 * t)), dim=-1)
    y[2, 0] = float("nan")
    factor = t.new_tensor([[0.2], [-0.1]])
    model = MultiOutputStateSpaceMaternGP(t, y, noise_factor=factor, learn_noise_factor=True)
    before = model.log_likelihood().detach()
    model.fit(steps=5)
    assert model.log_likelihood() >= before - 1e-8
    query = t.new_tensor([[0.2], [1.2]])
    latent = model.posterior(query)
    noisy = model.posterior(query, observation_noise=True)
    R = model.noise_covariance + torch.diag(model.noise_variance)
    expected = torch.kron(torch.eye(2, dtype=t.dtype), R.contiguous())
    torch.testing.assert_close(
        noisy.distribution.covariance_matrix - latent.distribution.covariance_matrix, expected
    )
    selected = model.posterior(query, output_indices=[1], observation_noise=True)
    torch.testing.assert_close(selected.mean, noisy.mean[..., 1:])
    torch.testing.assert_close(
        selected.distribution.covariance_matrix, noisy.distribution.covariance_matrix[1::2, 1::2]
    )
