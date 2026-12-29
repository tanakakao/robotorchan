"""Multistart deterministic estimation in physical coordinates."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from botorch.optim import OptimizationResult, scipy_minimize
from torch import Tensor

from robotorchan.inverse.posterior import InversePosterior
from robotorchan.inverse.problem import InverseProblem, _check_tensor
from robotorchan.physics.calibration import fit_calibration_map


@dataclass(frozen=True, eq=False)
class InverseFit:
    """Local estimates and diagnostics in input start order.

    Loss is half the residual sum of squares or negative log target.
    evaluations includes final diagnostics. Bounded fits retain BoTorch's
    termination reports. Unbounded calibration exposes only gradient norms.
    The lowest observed loss does not certify convergence or global optimality.
    """

    estimates: Tensor
    losses: Tensor
    projected_gradient_norms: Tensor
    evaluations: tuple[int, ...]
    reports: tuple[OptimizationResult, ...] | None

    @property
    def best_index(self) -> int:
        """First minimum-loss candidate, including iteration-limited runs."""
        return int(self.losses.argmin().item())

    @property
    def estimate(self) -> Tensor:
        """Physical parameters at the lowest returned loss."""
        return self.estimates[self.best_index]


def _fit(
    problem: InverseProblem,
    score: Callable[[Tensor], Tensor],
    starts: Tensor,
    max_iter: int,
) -> InverseFit:
    _check_tensor("starts", starts, problem.observed)
    if starts.ndim != 2 or not starts.numel() or starts.size(1) != problem.parameter_dim:
        raise ValueError("Expected nonempty starts [restarts, parameter_dim].")
    if starts.dtype not in (torch.float32, torch.float64) or not torch.isfinite(starts).all():
        raise ValueError("Expected finite float32 or float64 starts.")
    if type(max_iter) is not int or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    bounds = problem.bounds
    if bounds is not None and ((starts < bounds[0]) | (starts > bounds[1])).any():
        raise ValueError("All starts must be inside bounds.")

    estimates, losses, norms, counts, reports = [], [], [], [], []
    calls = 0

    def log_density(theta: Tensor) -> Tensor:
        nonlocal calls
        calls += 1
        value = score(theta)
        if not torch.isfinite(value):
            raise ValueError("Objective must be finite throughout optimization.")
        if not value.requires_grad:
            raise ValueError("Objective must be differentiable in the parameters.")
        return value

    for start in starts:
        calls = 0
        if bounds is None:
            result = fit_calibration_map(log_density, start, max_iter=max_iter)
            estimate, value, norm = result.mode, -result.log_density, result.gradient_norm
        else:
            estimate, value, norm, report = _fit_box(log_density, start, bounds, max_iter)
            reports.append(report)
        if not torch.isfinite(norm):
            raise ValueError("Nonfinite gradient at the returned estimate.")
        estimates.append(estimate)
        losses.append(value)
        norms.append(norm)
        counts.append(calls)

    return InverseFit(
        torch.stack(estimates),
        torch.stack(losses),
        torch.stack(norms),
        tuple(counts),
        tuple(reports) if reports else None,
    )


def _fit_box(
    log_density: Callable[[Tensor], Tensor], start: Tensor, bounds: Tensor, max_iter: int
) -> tuple[Tensor, Tensor, Tensor, OptimizationResult]:
    theta = start.detach().clone().requires_grad_(True)
    lower, upper = bounds.detach()

    def closure() -> tuple[Tensor, tuple[Tensor, ...]]:
        value = -log_density(theta)
        gradient = torch.autograd.grad(value, theta)
        if not torch.isfinite(gradient[0]).all():
            raise ValueError("Nonfinite objective gradient.")
        return value, gradient

    report = scipy_minimize(
        closure=closure,
        parameters={"theta": theta},
        bounds={"theta": (lower, upper)},
        options={"maxiter": max_iter},
    )
    value, (gradient,) = closure()
    point = theta.detach()
    # Project the negative gradient onto the feasible tangent cone at active bounds.
    blocked = ((point == lower) & (gradient > 0)) | ((point == upper) & (gradient < 0))
    norm = gradient.masked_fill(blocked, 0).norm()
    return point, value.detach(), norm, report


def fit_inverse_least_squares(
    problem: InverseProblem, starts: Tensor, *, max_iter: int = 100
) -> InverseFit:
    """Minimize half the sum of squared observed residuals from each physical start."""

    def score(theta: Tensor) -> Tensor:
        return -0.5 * problem.evaluate(theta).residual.square().sum()

    return _fit(problem, score, starts, max_iter)


def fit_inverse_map(
    posterior: InversePosterior, starts: Tensor, *, max_iter: int = 100
) -> InverseFit:
    """Maximize physical posterior density from starts [restarts, parameter_dim].

    Use an untransformed target finite and differentiable throughout the search
    region. Set explicit problem bounds for closed box constraints.
    """
    if posterior.transform is not None:
        raise ValueError("Physical MAP requires a posterior without a transform.")

    return _fit(posterior.problem, posterior, starts, max_iter)
