"""Dense GP equivalence and differentiability for exact state-space Matérn GPs."""

import pytest
import torch
from gpytorch.kernels import MaternKernel, ScaleKernel

from robotorchan.temporal import kalman_filter, kalman_smoother, matern_state_space


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_dense_gp_equivalence(nu):
    t = torch.tensor([0.0, 0.13, 0.4, 0.7, 1.0, 1.4], dtype=torch.double)
    y = torch.sin(3 * t)
    y[2] = float("nan")
    ell = t.new_tensor(0.6)
    variance = t.new_tensor(1.3)
    noise = t.new_tensor(0.08)
    system = matern_state_space(ell, variance, nu=nu)
    result = kalman_filter(system, t, y, noise)
    mean, covariance = kalman_smoother(result)
    kernel = ScaleKernel(MaternKernel(nu=nu)).double()
    kernel.base_kernel.lengthscale = ell
    kernel.outputscale = variance
    K = kernel(t[:, None]).to_dense()
    observed = torch.isfinite(y)
    Ky = K[observed][:, observed] + noise * torch.eye(int(observed.sum()), dtype=t.dtype)
    cross = K[:, observed]
    expected_mean = cross @ torch.linalg.solve(Ky, y[observed])
    expected_cov = K - cross @ torch.linalg.solve(Ky, cross.T)
    torch.testing.assert_close(mean[:, 0], expected_mean, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(
        covariance[:, 0, 0], expected_cov.diagonal(), atol=1e-7, rtol=1e-7
    )
    expected_ll = torch.distributions.MultivariateNormal(
        torch.zeros_like(y[observed]), covariance_matrix=Ky
    ).log_prob(y[observed])
    torch.testing.assert_close(result.log_likelihood, expected_ll, atol=1e-7, rtol=1e-7)
    for i in range(len(t)):
        prefix = kalman_filter(system, t[: i + 1], y[: i + 1], noise)
        torch.testing.assert_close(prefix.filtered_mean[-1], result.filtered_mean[i])


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_transition_and_gradients(nu):
    t = torch.linspace(0, 1, 8, dtype=torch.double)
    ell = t.new_tensor(0.4, requires_grad=True)
    var = t.new_tensor(1.2, requires_grad=True)
    noise = t.new_tensor(0.1, requires_grad=True)
    system = matern_state_space(ell, var, nu=nu)
    A, Q = system.discretize(t.new_tensor(0.2))
    torch.testing.assert_close(A @ system.P_inf @ A.T + Q, system.P_inf)
    assert torch.linalg.eigvalsh(Q).min() >= -1e-8
    result = kalman_filter(system, t, t.sin(), noise)
    grads = torch.autograd.grad(result.log_likelihood, (ell, var, noise))
    assert all(torch.isfinite(g) for g in grads)


def test_missing_and_heteroskedastic_observations():
    t = torch.arange(4, dtype=torch.double)
    system = matern_state_space(t.new_tensor(1.0), t.new_tensor(2.0))
    y = t.new_full((4,), float("nan"))
    result = kalman_filter(system, t, y, t.new_tensor([0.1, 0.2, 0.3, 0.4]))
    torch.testing.assert_close(result.filtered_mean, t.new_zeros((4, 2)))
    torch.testing.assert_close(result.filtered_covariance, system.P_inf.expand(4, 2, 2))
    assert result.log_likelihood == 0
    with pytest.raises(ValueError, match="strictly increasing"):
        kalman_filter(system, t.flip(0), y, t.new_tensor(0.1))
