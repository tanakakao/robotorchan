import pytest
import torch

from robotorchan.physics import PhysicalLinearDynamics
from robotorchan.temporal import kalman_filter, matern_state_space


def test_nonstationary_integrated_brownian_motion():
    times = torch.tensor([0.0, 0.1, 0.6, 1.0], dtype=torch.double)
    drift = times.new_tensor([[0.0, 1.0], [0.0, 0.0]])
    diffusion = times.new_tensor([[0.0, 0.0], [0.0, 2.0]])
    system = PhysicalLinearDynamics(drift, diffusion, times.new_tensor([[1.0, 0.0]]))
    mean, covariance = system.joint_moments(
        times, times.new_tensor([1.0, 3.0]), times.new_zeros(2, 2)
    )
    torch.testing.assert_close(mean[:, 0], 1 + 3 * times)
    low = torch.minimum(times[:, None], times[None, :])
    high = torch.maximum(times[:, None], times[None, :])
    expected = low.square() * (high - low / 3)
    torch.testing.assert_close(covariance, expected)
    a, q = system.discretize(times[-1])
    torch.testing.assert_close(a, times.new_tensor([[1.0, 1.0], [0.0, 1.0]]))
    torch.testing.assert_close(q, times.new_tensor([[2 / 3, 1.0], [1.0, 2.0]]))


def test_stationary_reference_and_existing_kalman():
    lengthscale = torch.tensor(0.7, dtype=torch.double)
    variance = lengthscale.new_tensor(1.2)
    stationary = matern_state_space(lengthscale, variance, nu=1.5)
    physical = PhysicalLinearDynamics(stationary.F, stationary.diffusion, stationary.H)
    for dt in (0.0, 0.01, 0.6, 10.0, 100.0):
        duration = lengthscale.new_tensor(dt)
        a, q = physical.discretize(duration)
        expected_a, expected_q = stationary.discretize(duration)
        torch.testing.assert_close(a, expected_a)
        torch.testing.assert_close(q, expected_q)
    times = lengthscale.new_tensor([0.0, 0.2, 0.8])
    mean, cov = physical.joint_moments(times, times.new_zeros(2), stationary.P_inf)
    reference = kalman_filter(stationary, times, times.new_full((3,), float("nan")), variance)
    torch.testing.assert_close(mean[:, 0], reference.predicted_mean[:, 0])
    torch.testing.assert_close(cov.diag(), reference.predicted_covariance[:, 0, 0])


def test_multichannel_initial_uncertainty_and_gradients():
    times = torch.tensor([0.0, 0.3, 1.0], dtype=torch.double)
    rate = times.new_tensor(0.8).requires_grad_()
    eye = torch.eye(2, dtype=times.dtype)
    system = PhysicalLinearDynamics(-rate * eye, 0.2 * eye, eye)
    mean, covariance = system.joint_moments(times, times.new_ones(2), eye)
    torch.testing.assert_close(mean, (-rate * times).exp()[:, None].expand(-1, 2))
    expected_var = (-2 * rate * times).exp()
    expected_var = expected_var + 0.1 / rate * (1 - expected_var)
    torch.testing.assert_close(covariance.diag(), expected_var.repeat_interleave(2))
    torch.testing.assert_close(covariance, covariance.T)
    assert torch.linalg.eigvalsh(covariance).min() > 0
    gradient = torch.autograd.grad(mean.sum() + covariance.sum(), rate)[0]
    assert torch.isfinite(gradient)
    with pytest.raises(ValueError, match="positive semidefinite"):
        system.joint_moments(times, times.new_ones(2), -eye)
    with pytest.raises(ValueError, match="increasing"):
        system.joint_moments(times.flip(0), times.new_ones(2), eye)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("duration", [0.0, 1e-7, 0.1, 1.0, 100.0])
def test_stationary_and_physical_discretization_against_ou(dtype, duration):
    ell = torch.tensor(0.7, dtype=dtype, requires_grad=True)
    variance = ell.new_tensor(1.2, requires_grad=True)
    dt = ell.new_tensor(duration)
    stationary = matern_state_space(ell, variance, nu=0.5)
    physical = PhysicalLinearDynamics(stationary.F, stationary.diffusion, stationary.H)
    expected_a = (-dt / ell).exp().reshape(1, 1)
    expected_q = (-variance * torch.expm1(-2 * dt / ell)).reshape(1, 1)
    for system in (stationary, physical):
        a, q = system.discretize(dt)
        torch.testing.assert_close(a, expected_a, rtol=2e-5, atol=1e-7)
        torch.testing.assert_close(q, expected_q, rtol=2e-5, atol=1e-12)
        assert torch.equal(q, q.T)
        assert q.item() >= 0
        gradients = torch.autograd.grad(a.sum() + q.sum(), (ell, variance), retain_graph=True)
        reference = torch.autograd.grad(
            expected_a.sum() + expected_q.sum(), (ell, variance), retain_graph=True
        )
        for actual, expected in zip(gradients, reference, strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-6)


def test_physical_discretization_preserves_nonstationary_growth():
    dt = torch.tensor(2.0, dtype=torch.double)
    rate = dt.new_tensor(0.4, requires_grad=True)
    diffusion = dt.new_tensor([[0.3]])
    system = PhysicalLinearDynamics(rate.reshape(1, 1), diffusion, dt.new_ones((1, 1)))
    a, q = system.discretize(dt)
    expected_a = (rate * dt).exp().reshape(1, 1)
    expected_q = diffusion * torch.expm1(2 * rate * dt) / (2 * rate)
    torch.testing.assert_close(a, expected_a)
    torch.testing.assert_close(q, expected_q)
    actual = torch.autograd.grad(a.sum() + q.sum(), rate)[0]
    expected = torch.autograd.grad(expected_a.sum() + expected_q.sum(), rate)[0]
    torch.testing.assert_close(actual, expected)
