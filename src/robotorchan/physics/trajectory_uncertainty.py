"""Coherent physical trajectory ensembles and conditional discrepancy draws."""

from collections.abc import Callable

import torch
from torch import Tensor

from robotorchan.physics.equation_learning.dynamics import physical_rollout
from robotorchan.temporal.forecast import ForecastResult


def physical_trajectory_forecast(
    rhs: Callable[[Tensor, Tensor, Tensor], Tensor],
    times: Tensor,
    initial_states: Tensor,
    parameters: Tensor,
    *,
    discrepancy: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None,
    max_step: float | None = None,
    max_substeps: int = 10000,
) -> ForecastResult:
    """Propagate paired joint draws through an entire deterministic ODE path.

    Initial states and parameters are (draws, states) and (draws, parameters).
    Preserve correlations by supplying paired samples from a joint posterior;
    each parameter vector is held fixed throughout its path. The optional
    discrepancy callback receives (times, path, theta) and returns ONE joint
    additive state-level discrepancy draw, not a rate or process increment.
    It can use a fitted GP posterior conditioned on the same parameter draw.
    The caller owns its stochastic sampling and conditional assumptions.
    Times include the initial state time; no future observations are used.
    """
    if (
        initial_states.ndim != 2
        or not initial_states.numel()
        or parameters.ndim != 2
        or len(parameters) != len(initial_states)
        or not parameters.numel()
        or not initial_states.is_floating_point()
        or any(
            value.dtype != initial_states.dtype
            or value.device != initial_states.device
            or not torch.isfinite(value).all()
            for value in (times, initial_states, parameters)
        )
    ):
        raise ValueError("Expected aligned finite paired initial states and parameter draws.")
    paths = []
    for initial, theta in zip(initial_states, parameters, strict=True):

        def dynamics(t: Tensor, state: Tensor, current_theta: Tensor = theta) -> Tensor:
            return rhs(t, state, current_theta)

        path = physical_rollout(
            dynamics, initial, times, max_step=max_step, max_substeps=max_substeps
        )
        if discrepancy is not None:
            delta = discrepancy(times, path, theta)
            if (
                not isinstance(delta, Tensor)
                or delta.shape != path.shape
                or delta.dtype != path.dtype
                or delta.device != path.device
                or not torch.isfinite(delta).all()
            ):
                raise ValueError("Discrepancy must be a finite joint draw matching the path.")
            path = path + delta
            if not torch.isfinite(path).all():
                raise ValueError("Nonfinite corrected physical path.")
        paths.append(path)
    samples = torch.stack(paths)
    return ForecastResult(samples.mean(0), samples.var(0, unbiased=False), samples)
