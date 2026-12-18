import pytest
import torch

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    calibration_laplace,
    fit_calibration_map,
    physical_trajectory_forecast,
)
from robotorchan.temporal import joint_forecast


def test_paired_draws_preserve_initial_parameter_dependence():
    times = torch.tensor([0.0, 0.2, 0.7, 1.0], dtype=torch.double)
    initial = times.new_tensor([[0.0], [1.0], [2.0]])
    theta = times.new_tensor([[2.0], [1.0], [0.0]])

    def rhs(t, state, parameters):
        return parameters

    result = physical_trajectory_forecast(rhs, times, initial, theta, max_step=0.1)
    expected = initial[:, None, :] + times[None, :, None] * theta[:, None, :]
    torch.testing.assert_close(result.samples, expected)
    torch.testing.assert_close(result.mean, expected.mean(0))
    torch.testing.assert_close(result.variance, expected.var(0, unbiased=False))
    torch.testing.assert_close(result.variance[-1], times.new_zeros(1), atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="paired"):
        physical_trajectory_forecast(rhs, times, initial, theta[:1])
    with pytest.raises(ValueError, match="Discrepancy"):
        physical_trajectory_forecast(
            rhs, times, initial, theta, discrepancy=lambda t, x, p: x[:, 0]
        )


def test_calibration_draws_and_joint_gp_discrepancy():
    torch.manual_seed(42)
    times = torch.linspace(0, 1, 5, dtype=torch.double)
    target = times.new_tensor([0.8])

    def log_density(theta):
        return -0.5 * ((theta - target) / 0.1).square().sum()

    fitted = fit_calibration_map(log_density, times.new_zeros(1))
    posterior = calibration_laplace(log_density, fitted.mode)
    theta = posterior.sample((8,))
    initial = times.new_ones(8, 1)
    x = times[:3, None]
    y = 0.02 * torch.sin(x)
    model = SingleTaskGP(x, y, train_Yvar=torch.full_like(y, 0.001))
    model.eval()
    recorded = []

    def rhs(t, state, parameters):
        return -parameters * state

    def discrepancy(t, path, parameters):
        draw = joint_forecast(model, t[:, None], num_samples=1).samples[0]
        recorded.append(draw)
        return draw

    result = physical_trajectory_forecast(
        rhs, times, initial, theta, discrepancy=discrepancy, max_step=0.025
    )
    expected = (-theta[:, None, :] * times[None, :, None]).exp()
    torch.testing.assert_close(result.samples - torch.stack(recorded), expected)
    assert result.samples.shape == (8, 5, 1)
    assert torch.isfinite(result.variance).all()
    assert (result.variance > 0).all()


def test_parameter_gradient_through_trajectory_ensemble():
    times = torch.tensor([0.0, 0.5, 1.0], dtype=torch.double)
    theta = times.new_tensor([[1.0], [2.0]]).requires_grad_()
    initial = times.new_zeros(2, 1).requires_grad_()
    result = physical_trajectory_forecast(lambda t, x, p: p, times, initial, theta)
    gradients = torch.autograd.grad(result.mean[-1].sum(), (theta, initial))
    for gradient in gradients:
        torch.testing.assert_close(gradient, times.new_full((2, 1), 0.5))
