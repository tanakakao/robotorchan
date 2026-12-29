from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from botorch.optim import OptimizationStatus
from torch.distributions import Independent, Normal, transforms

from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    fit_inverse_least_squares,
    fit_inverse_map,
)
from robotorchan.physics import calibration_laplace


def _posterior(problem):
    zero = problem.observed.new_zeros(problem.parameter_dim)
    return InversePosterior(
        problem=problem,
        prior=Independent(Normal(zero, 1.0), 1),
        noise=Independent(Normal(zero, 1.0), 1),
    )


@pytest.mark.parametrize("bounded", [False, True])
def test_linear_estimates_and_interior_laplace(bounded):
    y = torch.tensor([3.0, float("nan"), -4.0], dtype=torch.double)
    bounds = y.new_tensor([[-2.0, -1.0], [1.0, 3.0]]) if bounded else None
    forward = Mock(side_effect=lambda t: torch.stack((t[0], t.sum(), t[1])))
    problem = InverseProblem(
        parameter_dim=2, observed=y, mask=y.isfinite(), forward=forward, bounds=bounds
    )
    starts = y.new_tensor([[-1.0, 1.0], [0.0, 0.0]]).requires_grad_()
    original = starts.detach().clone()
    target = _posterior(problem)
    ls = fit_inverse_least_squares(problem, starts)
    fit = fit_inverse_map(target, starts)
    assert forward.call_count == sum(ls.evaluations) + sum(fit.evaluations)
    torch.testing.assert_close(starts, original)
    assert starts.grad is None
    for result, expected in [(ls, [3.0, -4.0]), (fit, [1.5, -2.0])]:
        point = y.new_tensor([1.0, -1.0] if bounded else expected)
        torch.testing.assert_close(result.estimates, point.expand_as(starts), rtol=1e-6, atol=1e-8)
        assert result.projected_gradient_norms.max() < 1e-6
        assert not result.estimates.requires_grad
        assert not result.losses.requires_grad
        if bounded:
            assert all(r.status == OptimizationStatus.SUCCESS for r in result.reports)
        else:
            assert result.reports is None
    torch.testing.assert_close(fit.losses, -target(fit.estimate).expand(2))
    if bounded:
        # Both nonzero components point downhill outside the box.
        mode = fit.estimate.clone().requires_grad_()
        torch.testing.assert_close(
            torch.autograd.grad(target(mode), mode)[0], y.new_tensor([1.0, -2.0])
        )
    else:
        posterior = calibration_laplace(target, fit.estimate)
        torch.testing.assert_close(posterior.variance, y.new_full((2,), 0.5))


def test_nonlinear_two_modes_and_stationary_nonminimum():
    y = torch.tensor([4.0], dtype=torch.double)
    problem = InverseProblem(
        parameter_dim=1, observed=y, forward=torch.square, bounds=y.new_tensor([[-3.0], [3.0]])
    )
    starts = y.new_tensor([[0.0], [-1.5], [1.5]])
    target = _posterior(problem)
    ls = fit_inverse_least_squares(problem, starts)
    fit = fit_inverse_map(target, starts)
    for result, radius in [(ls, 2.0), (fit, 3.5**0.5)]:
        expected = y.new_tensor([[0.0], [-radius], [radius]])
        torch.testing.assert_close(result.estimates, expected, rtol=1e-6, atol=1e-8)
        assert result.best_index == 1
        assert result.losses[0] > result.losses[1]
        assert result.projected_gradient_norms[0] == 0
    with pytest.raises(ValueError, match="positive definite"):
        calibration_laplace(target, fit.estimates[0])
    local = calibration_laplace(target, fit.estimate)
    torch.testing.assert_close(local.variance, y.new_tensor([1 / 14]), rtol=1e-5, atol=1e-8)


def test_report_iteration_limit_and_reject_transformed_map():
    y = torch.tensor([4.0], dtype=torch.float32)
    p = InverseProblem(
        parameter_dim=1, observed=y, forward=torch.square, bounds=y.new_tensor([[0.0], [3.0]])
    )
    starts = y.new_tensor([[0.5]])
    fit = fit_inverse_map(_posterior(p), starts, max_iter=1)
    assert fit.estimate.dtype == starts.dtype
    assert fit.reports[0].status != OptimizationStatus.SUCCESS
    assert fit.projected_gradient_norms[0] > 1e-3
    with pytest.raises(ValueError, match="transform"):
        fit_inverse_map(replace(_posterior(p), transform=transforms.ExpTransform()), starts)


@pytest.mark.parametrize(
    "starts",
    [
        torch.ones(1),
        torch.ones(1, 2),
        torch.empty(0, 1),
        torch.ones(1, 1, dtype=torch.double),
        torch.ones(1, 1, device="meta"),
        torch.tensor([[float("nan")]]),
        torch.tensor([[0.0], [2.0]]),
    ],
)
def test_validate_all_starts_before_simulation(starts):
    forward = Mock()
    p = InverseProblem(
        parameter_dim=1,
        observed=torch.ones(1),
        forward=forward,
        bounds=torch.tensor([[0.0], [1.0]]),
    )
    with pytest.raises(ValueError, match="starts"):
        fit_inverse_least_squares(p, starts)
    forward.assert_not_called()


def test_failures_are_not_penalties():
    p = InverseProblem(parameter_dim=1, observed=torch.ones(1), forward=lambda t: t.detach())
    starts = torch.ones(1, 1)
    with pytest.raises(ValueError, match="max_iter"):
        fit_inverse_least_squares(p, starts, max_iter=0)
    with pytest.raises(ValueError, match="differentiable"):
        fit_inverse_least_squares(p, starts)
    with pytest.raises(ValueError, match="finite"):
        fit_inverse_least_squares(replace(p, forward=lambda t: t * float("nan")), starts)


def test_linear_box_separates_least_squares_and_interior_map():
    y = torch.tensor([4.0], dtype=torch.double)
    p = InverseProblem(
        parameter_dim=1, observed=y, forward=lambda t: t, bounds=y.new_tensor([[-3.0], [3.0]])
    )
    starts = y.new_tensor([[0.0], [-1.5], [1.5]])
    target = _posterior(p)
    ls = fit_inverse_least_squares(p, starts)
    fit = fit_inverse_map(target, starts)
    torch.testing.assert_close(ls.estimates, torch.full_like(starts, 3.0))
    torch.testing.assert_close(ls.losses, y.new_full((3,), 0.5))
    torch.testing.assert_close(fit.estimates, torch.full_like(starts, 2.0))
    torch.testing.assert_close(
        calibration_laplace(target, fit.estimate).variance, y.new_tensor([0.5])
    )


def test_nonfinite_gradient_at_bound_is_rejected():
    y = torch.ones(1, dtype=torch.double)
    p = InverseProblem(
        parameter_dim=1, observed=y, forward=torch.sqrt, bounds=y.new_tensor([[0.0], [2.0]])
    )
    with pytest.raises(ValueError, match="gradient"):
        fit_inverse_least_squares(p, y.new_zeros(1, 1))
