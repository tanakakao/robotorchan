"""Tensor-first observation retention and forgetting policies."""

import math

import torch
from torch import Tensor

from robotorchan.temporal.axis import validate_times


def temporal_window_indices(
    times: Tensor,
    *,
    as_of: float,
    max_count: int | None = None,
    max_age: float | None = None,
) -> Tensor:
    """Select observed rows at or before as_of, optionally limiting age/count."""
    validate_times(times)
    if not math.isfinite(as_of):
        raise ValueError("as_of must be finite")
    if max_count is not None and max_count < 1:
        raise ValueError("max_count must be positive")
    if max_age is not None and (not math.isfinite(max_age) or max_age < 0):
        raise ValueError("max_age must be finite and nonnegative")
    eligible = times <= as_of
    if max_age is not None:
        eligible = eligible & (times >= as_of - max_age)
    indices = torch.where(eligible)[0]
    indices = indices[torch.argsort(times[indices], stable=True)]
    if max_count is not None:
        indices = indices[-max_count:]
    return indices


def temporal_forgetting_weights(
    times: Tensor,
    *,
    as_of: float,
    half_life: float,
) -> Tensor:
    """Return unnormalized power-likelihood weights, excluding future rows."""
    validate_times(times)
    if not math.isfinite(as_of) or not math.isfinite(half_life) or half_life <= 0:
        raise ValueError("as_of must be finite and half_life positive and finite")
    age = (as_of - times).clamp_min(0)
    return torch.where(times <= as_of, torch.exp2(-age / half_life), 0.0)


def weighted_observation_variance(variance: Tensor, weights: Tensor) -> Tensor:
    """Convert aligned fixed Gaussian observation variances to power-likelihood noise.

    Rows must already be selected, with positive finite weights and physical
    variances. The result is effective training noise, not prediction noise.
    This tensor operation is independent of model or time-coordinate choice.
    """
    if (
        variance.ndim != 2
        or weights.shape != (len(variance),)
        or not variance.is_floating_point()
        or weights.dtype != variance.dtype
        or weights.device != variance.device
    ):
        raise ValueError("Variance and weights must be aligned floating tensors")
    if not torch.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Observation variances must be positive and finite")
    if not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Weights must be positive and finite")
    effective_noise = variance / weights[:, None]
    if not torch.isfinite(effective_noise).all() or (effective_noise <= 0).any():
        raise ValueError("Effective noise overflow or underflow; check variance and weights")
    return effective_noise
