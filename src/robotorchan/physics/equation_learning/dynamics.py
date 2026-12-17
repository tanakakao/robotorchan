"""Trajectory-based identification and independent validation of autonomous equations."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.physics.equation_learning.discovery import (
    EquationLibrary,
    SparseEquationResult,
    fit_sparse_equations,
)


def _validate_trajectory(times: Tensor, states: Tensor, *, min_points: int = 2) -> None:
    if (
        times.ndim != 1
        or states.ndim != 2
        or len(times) != len(states)
        or len(times) < min_points
        or states.shape[1] < 1
        or not states.is_floating_point()
        or times.dtype != states.dtype
        or times.device != states.device
        or not torch.isfinite(times).all()
        or not torch.isfinite(states).all()
        or not (times.diff() > 0).all()
    ):
        raise ValueError("Require finite aligned states and strictly increasing times.")


def trajectory_derivative_data(
    times: Tensor, states: Tensor, *, derivatives: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Align state and derivative rows within one trajectory.

    Supplied derivatives retain all rows. Otherwise use the derivative of
    the local three-point quadratic on an irregular grid, excluding endpoints.
    This centered estimate is offline only; split trajectories before calling.
    """
    _validate_trajectory(times, states, min_points=2 if derivatives is not None else 3)
    if derivatives is not None:
        if (
            derivatives.shape != states.shape
            or derivatives.dtype != states.dtype
            or derivatives.device != states.device
            or not torch.isfinite(derivatives).all()
        ):
            raise ValueError("Derivatives must match finite state observations.")
        return states, derivatives
    left = (times[1:-1] - times[:-2]).unsqueeze(-1)
    right = (times[2:] - times[1:-1]).unsqueeze(-1)
    backward = (states[1:-1] - states[:-2]) / left
    forward = (states[2:] - states[1:-1]) / right
    estimate = (right * backward + left * forward) / (left + right)
    return states[1:-1], estimate


def fit_trajectory_equations(
    library: EquationLibrary,
    trajectories: Sequence[tuple[Tensor, Tensor]],
    *,
    derivatives: Sequence[Tensor] | None = None,
    threshold: float = 0.05,
    ridge: float = 0.0,
    max_iter: int = 20,
) -> SparseEquationResult:
    """Pool derivative observations without differencing across trajectory boundaries."""
    if not trajectories or (derivatives is not None and len(derivatives) != len(trajectories)):
        raise ValueError("Require trajectories and one derivative array per supplied trajectory.")
    aligned = [
        trajectory_derivative_data(
            t, x, derivatives=None if derivatives is None else derivatives[i]
        )
        for i, (t, x) in enumerate(trajectories)
    ]
    states, rates = zip(*aligned, strict=True)
    return fit_sparse_equations(
        library,
        torch.cat(states),
        torch.cat(rates),
        threshold=threshold,
        ridge=ridge,
        max_iter=max_iter,
    )


def equation_rollout(
    library: EquationLibrary,
    result: SparseEquationResult,
    initial_state: Tensor,
    times: Tensor,
    *,
    max_step: float | None = None,
    max_substeps: int = 10000,
) -> Tensor:
    """Explicit RK4 validation for autonomous, nonstiff state equations.

    Integrate on the requested increasing time grid with optional subdivision.
    No fitting or conditioning on held-out states is performed.
    """
    if library.variables != result.variables or library.expressions != result.expressions:
        raise ValueError("Library must match the fitted equation.")
    if initial_state.ndim != 1 or initial_state.shape[0] != len(library.variables):
        raise ValueError("Initial state must match library variables.")
    if result.coefficients.shape != (len(library.expressions), initial_state.numel()):
        raise ValueError("Rollout requires one equation per state dimension.")
    coefficients = result.coefficients.to(initial_state)

    def rhs(time: Tensor, state: Tensor) -> Tensor:
        return (library(state.unsqueeze(0)) @ coefficients).squeeze(0)

    return physical_rollout(rhs, initial_state, times, max_step=max_step, max_substeps=max_substeps)


def physical_rollout(
    rhs: Callable[[Tensor, Tensor], Tensor],
    initial_state: Tensor,
    times: Tensor,
    *,
    max_step: float | None = None,
    max_substeps: int = 10000,
) -> Tensor:
    """Differentiable nonstiff RK4 for explicit time-dependent physical dynamics.

    The callable receives scalar physical time and a state vector. Known
    forcing can be evaluated inside it at each RK4 stage. No future observed
    states are consumed. Gradients through states and RHS parameters are
    retained; step counts are discrete and not differentiable.
    """
    if initial_state.ndim != 1:
        raise ValueError("Initial state must be a vector.")
    _validate_trajectory(times, initial_state.expand(len(times), -1))
    if max_step is not None and (not math.isfinite(max_step) or max_step <= 0):
        raise ValueError("Maximum step must be finite and positive.")
    if type(max_substeps) is not int or max_substeps < 1:
        raise ValueError("Require a positive substep limit.")
    intervals = times.diff()
    counts = [1 if max_step is None else math.ceil(dt.item() / max_step) for dt in intervals]
    if sum(counts) > max_substeps:
        raise ValueError("Rollout exceeds the substep limit.")

    def rate(t: Tensor, x: Tensor) -> Tensor:
        value = rhs(t, x)
        if (
            not isinstance(value, Tensor)
            or value.shape != x.shape
            or value.dtype != x.dtype
            or value.device != x.device
            or not torch.isfinite(value).all()
        ):
            raise ValueError("RHS must return finite rates matching the state.")
        return value

    state = initial_state
    path = [state]
    for t, interval, count in zip(times[:-1], intervals, counts, strict=True):
        h = interval / count
        for j in range(count):
            step_time = t + j * h
            k1 = rate(step_time, state)
            k2 = rate(step_time + h / 2, state + h * k1 / 2)
            k3 = rate(step_time + h / 2, state + h * k2 / 2)
            k4 = rate(step_time + h, state + h * k3)
            state = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            if not torch.isfinite(state).all():
                raise ValueError("Nonfinite equation rollout.")
        path.append(state)
    return torch.stack(path)


@dataclass(frozen=True)
class EquationValidation:
    derivative_rmse: Tensor
    active_terms: int
    trajectory_rmse: Tensor | None = None


def validate_equations(
    library: EquationLibrary,
    result: SparseEquationResult,
    trajectories: Sequence[tuple[Tensor, Tensor]],
    *,
    derivatives: Sequence[Tensor] | None = None,
    rollout: bool = True,
    max_step: float | None = None,
) -> EquationValidation:
    """Score independent trajectories; pooled RMSE per output, excluding initial states."""
    if library.variables != result.variables or library.expressions != result.expressions:
        raise ValueError("Library must match the fitted equation.")
    if not trajectories or (derivatives is not None and len(derivatives) != len(trajectories)):
        raise ValueError("Require validation trajectories and aligned derivative arrays.")
    rate_errors = []
    state_errors = []
    with torch.no_grad():
        for i, (times, states) in enumerate(trajectories):
            x, y = trajectory_derivative_data(
                times, states, derivatives=None if derivatives is None else derivatives[i]
            )
            prediction = library(x) @ result.coefficients.to(x)
            if prediction.shape != y.shape:
                raise ValueError("Equation outputs must match derivative observations.")
            rate_errors.append(prediction - y)
            if rollout:
                path = equation_rollout(library, result, states[0], times, max_step=max_step)
                state_errors.append(path[1:] - states[1:])
        return EquationValidation(
            torch.cat(rate_errors).square().mean(dim=0).sqrt(),
            int(result.support.sum().item()),
            torch.cat(state_errors).square().mean(dim=0).sqrt() if rollout else None,
        )


def select_sparse_equations(
    library: EquationLibrary,
    training: Sequence[tuple[Tensor, Tensor]],
    validation: Sequence[tuple[Tensor, Tensor]],
    *,
    thresholds: Sequence[float],
    training_derivatives: Sequence[Tensor] | None = None,
    validation_derivatives: Sequence[Tensor] | None = None,
    ridge: float = 0.0,
    complexity_penalty: float = 0.0,
) -> tuple[SparseEquationResult, tuple[EquationValidation, ...]]:
    """Select threshold by held-out derivative RMSE plus active-term penalty.

    Caller must provide disjoint trajectories or time blocks. Validation is
    used for selection, not final unbiased performance reporting. The penalty
    and aggregate RMSE assume commensurate output units.
    """
    if not thresholds or not math.isfinite(complexity_penalty) or complexity_penalty < 0:
        raise ValueError("Require thresholds and nonnegative finite complexity penalty.")
    results = []
    scores = []
    for threshold in thresholds:
        result = fit_trajectory_equations(
            library, training, derivatives=training_derivatives, threshold=threshold, ridge=ridge
        )
        score = validate_equations(
            library, result, validation, derivatives=validation_derivatives, rollout=False
        )
        results.append(result)
        scores.append(score)
    best = min(
        range(len(scores)),
        key=lambda i: (
            scores[i].derivative_rmse.mean().item() + complexity_penalty * scores[i].active_terms
        ),
    )
    return results[best], tuple(scores)
