"""Trust-region adaptation without a permanent historical incumbent."""

import math
from dataclasses import replace

import torch
from torch import Tensor

from robotorchan.optim.trust_region.turbo import (
    TuRBOState,
    restart_turbo_state,
    turbo_trust_region_bounds,
    update_turbo_state,
)


def dynamic_trust_region_bounds(
    center: Tensor,
    bounds: Tensor,
    *,
    length: float,
    fixed_indices: tuple[int, ...],
    dimension_weights: Tensor | None = None,
) -> Tensor:
    """Shrink decision coordinates only; preserve global time/context bounds.

    The center is a full-input design at the target time. Fixed coordinates
    are subsequently enforced by the time-fixed optimizer. Mixed discrete
    coordinates may also be excluded from shrinking, but must not be treated
    as continuous distance coordinates.
    """
    if bounds.ndim != 2 or bounds.shape[0] != 2 or center.shape != bounds.shape[1:]:
        raise ValueError("Expected full-input center and bounds")
    d = bounds.shape[-1]
    if (
        len(set(fixed_indices)) != len(fixed_indices)
        or any(type(i) is not int or not 0 <= i < d for i in fixed_indices)
        or not fixed_indices
    ):
        raise ValueError("Expected unique fixed coordinate indices")
    active = [i for i in range(d) if i not in fixed_indices]
    if not active:
        raise ValueError("At least one continuous decision coordinate is required")
    local = bounds.clone()
    local[:, active] = turbo_trust_region_bounds(
        center[active],
        bounds[:, active],
        length=length,
        dimension_weights=dimension_weights,
    )
    return local


def update_dynamic_trust_region(
    state: TuRBOState,
    values: Tensor,
    *,
    reference_value: float,
    maximize: bool = True,
    relative_improvement: float = 1e-3,
    restart_length: float | None = None,
) -> TuRBOState:
    """Update TuRBO counters against a frozen same-time reference.

    The reference must be computed at proposal time from the target-time
    incumbent or its prediction, not the all-time best observation.
    Raw historical best values are not meaningful for a changing objective.
    This is a dynamic trust-region heuristic, not a regret guarantee.
    """
    if not math.isfinite(reference_value) or not torch.isfinite(values).all():
        raise ValueError("Expected finite reference and observations")
    if state.restart_triggered:
        raise ValueError("Restart the trust region before accepting another batch")
    signed = values if maximize else -values
    ref = reference_value if maximize else -reference_value
    # Preserve geometry and counters; replace the comparison baseline.
    current = replace(state, best_value=ref, observed_best_value=ref)
    updated = update_turbo_state(current, signed, relative_improvement=relative_improvement)
    if updated.restart_triggered and restart_length is not None:
        updated = restart_turbo_state(updated, length=restart_length)
    return updated
