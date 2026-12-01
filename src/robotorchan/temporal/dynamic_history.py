"""Past-only dynamic optimization history selection."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.temporal.online import temporal_forgetting_weights, temporal_window_indices


@dataclass(frozen=True)
class DynamicHistory:
    """Selected original row indices and Gaussian power-likelihood weights."""

    indices: Tensor
    weights: Tensor


def select_dynamic_history(
    times: Tensor,
    *,
    decision_time: float,
    available_times: Tensor | None = None,
    max_count: int | None = None,
    max_age: float | None = None,
    restart_time: float | None = None,
    half_life: float | None = None,
) -> DynamicHistory:
    """Select observed and resolved rows; age is measured from evaluation time.

    Restart boundaries are inclusive. Windows operate on resolved rows,
    not on the entire archive. Weights are unnormalized and do not by
    themselves update a model or define its observation variance.
    """
    if (
        times.ndim != 1
        or not times.is_floating_point()
        or not torch.isfinite(times).all()
        or not math.isfinite(decision_time)
    ):
        raise ValueError("Expected finite times and decision time")
    available = times if available_times is None else available_times
    if (
        available.shape != times.shape
        or available.dtype != times.dtype
        or available.device != times.device
        or not torch.isfinite(available).all()
        or (available < times).any()
    ):
        raise ValueError("Availability must align and cannot precede evaluation")
    eligible = (times <= decision_time) & (available <= decision_time)
    if restart_time is not None:
        if not math.isfinite(restart_time) or restart_time > decision_time:
            raise ValueError("Restart must be finite and no later than decision time")
        eligible &= times >= restart_time
    rows = torch.where(eligible)[0]
    if not len(rows):
        raise ValueError("No available observations")
    selected = temporal_window_indices(
        times[rows], as_of=decision_time, max_count=max_count, max_age=max_age
    )
    rows = rows[selected]
    if not len(rows):
        raise ValueError("No available observations in the requested window")
    weights = (
        torch.ones_like(times[rows])
        if half_life is None
        else temporal_forgetting_weights(times[rows], as_of=decision_time, half_life=half_life)
    )
    return DynamicHistory(rows, weights)
