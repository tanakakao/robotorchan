"""Correlated channel and colored measurement noise against dense conditioning."""

import pytest
import torch
from gpytorch.kernels import MaternKernel

from robotorchan.temporal import (
    coregionalized_state_space,
    correlated_observation_state,
    filter_correlated_observations,
    kalman_smoother,
    matern_state_space,
    multivariate_kalman_filter,
    observation_component_moments,
)


def test_correlated_channel_noise_masked_likelihood():
    t = torch.tensor([0.0, 0.2, 0.7], dtype=torch.double)
    component = matern_state_space(t.new_tensor(0.4), t.new_tensor(1.0))
    W = t.new_tensor([[1.0, 0.2], [0.5, 0.8]])
    system = coregionalized_state_space([component, component], W)
    y = t.new_tensor([[0.4, 0.7], [float("nan"), 0.2], [0.3, -0.1]])
    diagonal = t.new_tensor([0.02, 0.03])
    R = t.new_tensor([[0.08, -0.03], [-0.03, 0.09]])
    R = torch.stack((R, R * 2, R * 0.5)).requires_grad_()
    result = multivariate_kalman_filter(system, t, y, diagonal, noise_covariance=R)
    kernel = MaternKernel(nu=1.5).double()
    kernel.lengthscale = 0.4
    K = torch.kron(kernel(t[:, None]).to_dense(), W @ W.T)
    K = K + torch.block_diag(*(r + torch.diag(diagonal) for r in R))
    mask = torch.isfinite(y).flatten()
    target = y.flatten()[mask]
    expected = torch.distributions.MultivariateNormal(
        torch.zeros_like(target), covariance_matrix=K[mask][:, mask]
    ).log_prob(target)
    torch.testing.assert_close(result.log_likelihood, expected, atol=1e-7, rtol=1e-7)
    assert torch.isfinite(torch.autograd.grad(result.log_likelihood, R)[0]).all()
    with pytest.raises(ValueError, match="positive semidefinite"):
        multivariate_kalman_filter(system, t, y, diagonal, noise_covariance=-R.detach())


def test_colored_noise_signal_error_posterior_matches_dense():
    t = torch.tensor([0.0, 0.1, 0.4, 0.8], dtype=torch.double)
    signal = matern_state_space(t.new_tensor(0.6), t.new_tensor(1.2), nu=1.5)
    error = matern_state_space(t.new_tensor(0.1), t.new_tensor(0.3), nu=0.5)
    state = correlated_observation_state(signal, error)
    y = t.new_tensor([[0.4], [float("nan")], [0.1], [-0.2]])
    white = t.new_tensor(0.04)
    result = filter_correlated_observations(state, t, y, white)
    sm, sc = kalman_smoother(result)
    means, cov = observation_component_moments(state, sm, sc)
    kf = MaternKernel(nu=1.5).double()
    kf.lengthscale = 0.6
    ke = MaternKernel(nu=0.5).double()
    ke.lengthscale = 0.1
    Kf = 1.2 * kf(t[:, None]).to_dense()
    Ke = 0.3 * ke(t[:, None]).to_dense()
    mask = torch.isfinite(y[:, 0])
    C = (Kf + Ke + white * torch.eye(len(t), dtype=t.dtype))[mask][:, mask]
    target = y[mask, 0]
    alpha = torch.linalg.solve(C, target)
    cross_f, cross_e = Kf[:, mask], Ke[:, mask]
    torch.testing.assert_close(means[:, 0, 0], cross_f @ alpha, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(means[:, 1, 0], cross_e @ alpha, atol=1e-7, rtol=1e-7)
    expected_cross = -(cross_f * torch.linalg.solve(C, cross_e.T).T).sum(-1)
    torch.testing.assert_close(cov[:, 0, 1], expected_cross, atol=1e-7, rtol=1e-7)
    expected_var = Kf.diagonal() - (cross_f * torch.linalg.solve(C, cross_f.T).T).sum(-1)
    torch.testing.assert_close(cov[:, 0, 0], expected_var, atol=1e-7, rtol=1e-7)
    assert (cov[:, 0, 1] < 0).any()
