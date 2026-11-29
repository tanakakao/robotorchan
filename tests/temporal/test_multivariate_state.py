"""Compare multivariate finite-state inference to dense GP conditioning."""

import torch
from gpytorch.kernels import MaternKernel

from robotorchan.temporal import (
    coregionalized_state_space,
    kalman_smoother,
    matern_state_space,
    multivariate_future_moments,
    multivariate_kalman_filter,
)


def test_coregionalized_filter_matches_dense_gp_with_missing_channels():
    t = torch.tensor([0.0, 0.1, 0.35, 0.7], dtype=torch.double)
    y = t.new_tensor([[1, float("nan")], [0.3, 0.8], [float("nan"), 0.2], [0.1, -0.2]])
    noise = t.new_tensor([0.05, 0.08])
    ell = t.new_tensor([0.3, 0.8]).requires_grad_()
    mixing = t.new_tensor([[1.0, 0.4], [-0.5, 0.8]]).requires_grad_()
    components = [
        matern_state_space(ell[0], t.new_tensor(1.0), nu=0.5),
        matern_state_space(ell[1], t.new_tensor(1.0), nu=1.5),
    ]
    system = coregionalized_state_space(components, mixing)
    result = multivariate_kalman_filter(system, t, y, noise)
    query = t.new_tensor([[0.8, 1.1], [1.2, 0.9]])
    mean, cov = multivariate_future_moments(system, result, t[-1], query)

    def kernel(a, b):
        value = a.new_zeros(len(a) * 2, len(b) * 2)
        for r, nu in enumerate((0.5, 1.5)):
            k = MaternKernel(nu=nu).double()
            k.lengthscale = ell[r].detach()
            temporal = k(a[:, None], b[:, None]).to_dense()
            value = value + torch.kron(temporal, torch.outer(mixing[:, r], mixing[:, r]))
        return value

    mask = torch.isfinite(y).flatten()
    K = kernel(t, t)[mask][:, mask] + torch.diag(noise.expand_as(y).flatten()[mask])
    target = y.flatten()[mask]
    expected_ll = torch.distributions.MultivariateNormal(
        torch.zeros_like(target), covariance_matrix=K
    ).log_prob(target)
    torch.testing.assert_close(result.log_likelihood, expected_ll, atol=1e-7, rtol=1e-7)
    for i, row in enumerate(query):
        cross = kernel(row, t)[:, mask]
        expected_mean = cross @ torch.linalg.solve(K, target)
        expected_cov = kernel(row, row) - cross @ torch.linalg.solve(K, cross.T)
        torch.testing.assert_close(mean[i].flatten(), expected_mean, atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(cov[i], expected_cov, atol=1e-7, rtol=1e-7)
    sm, sc = kalman_smoother(result)
    full_cross = kernel(t, t)[:, mask]
    expected = full_cross @ torch.linalg.solve(K, target)
    torch.testing.assert_close((sm @ system.H.T).flatten(), expected, atol=1e-7, rtol=1e-7)
    assert torch.isfinite(sc).all()
    for grad in torch.autograd.grad(result.log_likelihood + mean.sum(), (ell, mixing)):
        assert torch.isfinite(grad).all()


def test_separable_spatial_covariance_and_asynchronous_prefix():
    t = torch.tensor([0.0, 0.2, 0.5], dtype=torch.double)
    B = t.new_tensor([[1.0, 0.7], [0.7, 1.0]])
    component = matern_state_space(t.new_tensor(0.4), t.new_tensor(1.0))
    system = coregionalized_state_space([component, component], torch.linalg.cholesky(B))
    torch.testing.assert_close(system.H @ system.P_inf @ system.H.T, B)
    y = t.new_tensor([[1.0, float("nan")], [float("nan"), 0.8], [float("nan"), float("nan")]])
    result = multivariate_kalman_filter(system, t, y, t.new_tensor(0.1))
    prefix = multivariate_kalman_filter(system, t[:2], y[:2], t.new_tensor(0.1))
    torch.testing.assert_close(result.filtered_mean[:2], prefix.filtered_mean)
    torch.testing.assert_close(result.filtered_mean[-1], result.predicted_mean[-1])
