"""Strong- and weak-constraint variational assimilation in physical coordinates."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.physics.calibration import CalibrationResult, fit_calibration_map


@dataclass(frozen=True)
class VariationalAssimilationResult:
    """Optimized trajectory and MAP diagnostics for the fitted state variables."""

    trajectory: Tensor
    optimization: CalibrationResult


def variational_assimilation(
    times: Tensor,
    observations: Tensor,
    background_mean: Tensor,
    background_covariance: Tensor,
    *,
    transition: Callable[[Tensor, Tensor, Tensor], Tensor],
    observation: Callable[[Tensor, Tensor], Tensor],
    observation_covariance: Tensor,
    process_covariance: Tensor | None = None,
    max_iter: int = 100,
) -> VariationalAssimilationResult:
    """Fit the initial state over a window (3D-Var for one observation time).

    Strong-constraint 4D-Var assumes deterministic dynamics. Observation
    errors are independent across times, with a shared positive definite
    sensor covariance. NaN sensor entries are omitted. The returned trajectory
    uses the entire window and is not a causal forecast.
    With process_covariance, optimize all states (weak-constraint 4D-Var).
    This shared discrete covariance must be positive definite.
    """
    if (
        times.ndim != 1
        or not times.numel()
        or not times.is_floating_point()
        or not torch.isfinite(times).all()
        or not (times.diff() > 0).all()
        or background_mean.ndim != 1
        or not background_mean.numel()
        or observations.ndim != 2
        or observations.shape[0] != times.numel()
        or not observations.shape[1]
    ):
        raise ValueError("Expected increasing times and nonempty state and sensor vectors.")
    d, m = background_mean.numel(), observations.shape[1]
    for value in (observations, background_mean, background_covariance, observation_covariance):
        if value.dtype != times.dtype or value.device != times.device:
            raise ValueError("All tensors must share time dtype and device.")
    if torch.isinf(observations).any() or not torch.isfinite(background_mean).all():
        raise ValueError("Invalid observations or background mean.")

    def factor(value: Tensor, dim: int) -> Tensor:
        if (
            value.shape != (dim, dim)
            or not torch.isfinite(value).all()
            or not torch.allclose(value, value.T)
        ):
            raise ValueError("Expected finite symmetric covariance.")
        return torch.linalg.cholesky(value)

    B = factor(background_covariance, d)
    factor(observation_covariance, m)
    Q = None
    if process_covariance is not None:
        if process_covariance.dtype != times.dtype or process_covariance.device != times.device:
            raise ValueError("Process covariance must share time dtype and device.")
        Q = factor(process_covariance, d)
    masks = ~observations.isnan()
    factors = [
        factor(observation_covariance[mask][:, mask], int(mask.sum())) if mask.any() else None
        for mask in masks
    ]

    def rollout(initial: Tensor) -> Tensor:
        states = [initial]
        for i in range(1, len(times)):
            state = transition(states[-1], times[i - 1], times[i])
            if state.shape != initial.shape or not torch.isfinite(state).all():
                raise ValueError("Transition must return a finite state vector.")
            states.append(state)
        return torch.stack(states)

    def quadratic(residual: Tensor, chol: Tensor) -> Tensor:
        return torch.linalg.solve_triangular(chol, residual[:, None], upper=False).square().sum()

    def log_density(parameters: Tensor) -> Tensor:
        states = rollout(parameters) if Q is None else parameters.reshape(-1, d)
        cost = quadratic(states[0] - background_mean, B)
        if Q is not None:
            for i in range(1, len(times)):
                predicted = transition(states[i - 1], times[i - 1], times[i])
                if predicted.shape != (d,) or not torch.isfinite(predicted).all():
                    raise ValueError("Transition must return a finite state vector.")
                cost = cost + quadratic(states[i] - predicted, Q)
        for state, time, row, mask, chol in zip(
            states, times, observations, masks, factors, strict=True
        ):
            if chol is not None:
                predicted = observation(state, time)
                if predicted.shape != (m,) or not torch.isfinite(predicted).all():
                    raise ValueError("Observation map must return a finite sensor vector.")
                cost = cost + quadratic(row[mask] - predicted[mask], chol)
        return -0.5 * cost

    start = background_mean if Q is None else rollout(background_mean).detach().flatten()
    result = fit_calibration_map(log_density, start, max_iter=max_iter)
    trajectory = rollout(result.mode) if Q is None else result.mode.reshape(-1, d)
    return VariationalAssimilationResult(trajectory.detach(), result)
