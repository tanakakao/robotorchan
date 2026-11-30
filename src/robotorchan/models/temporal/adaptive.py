"""Adaptive streaming GP updates with explicit replay ownership."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from robotorchan.models.temporal.streaming import StreamingVariationalGP
from robotorchan.temporal.drift import CUSUMState, RetrainingPolicy, predictive_residuals
from robotorchan.temporal.online import temporal_window_indices


@dataclass(frozen=True)
class AdaptiveUpdateResult:
    """Model and diagnostics after one successful prequential update."""

    model: StreamingVariationalGP
    state: CUSUMState
    observations_since_fit: int
    action: Literal["update", "forget", "window_refit", "full_refit"]
    residuals: Tensor
    nlpd: Tensor


def adaptive_streaming_update(
    model: StreamingVariationalGP,
    X: Tensor,
    Y: Tensor,
    *,
    policy: RetrainingPolicy,
    state: CUSUMState,
    observations_since_fit: int,
    history_X: Tensor | None = None,
    history_Y: Tensor | None = None,
    refit: Callable[[Tensor, Tensor], StreamingVariationalGP] | None = None,
    window_size: int = 100,
    forgetting: float = 0.95,
    allowance: float = 0.5,
    time_dim: int = 0,
) -> AdaptiveUpdateResult:
    """Score a new batch before assimilation, then execute exactly one action.

    History, when needed for refitting, contains only observations preceding
    the new batch. The caller owns history retention and the refit factory.
    A refit factory must return a newly fitted streaming model, without
    mutating the supplied model. Normal updates mutate the supplied model.
    This API uses the model's homoskedastic observation noise.
    """
    if X.ndim != 2 or not len(X) or not 0 <= time_dim < X.shape[-1]:
        raise ValueError("Expected nonempty matrix inputs and a valid time dimension")
    if Y.shape != (len(X), 1) or not torch.isfinite(Y).all():
        raise ValueError("Expected finite scalar outcomes")
    if observations_since_fit < 0 or window_size < 1:
        raise ValueError("Invalid observation count or window size")
    if not math.isfinite(forgetting) or not 0 <= forgetting <= 1:
        raise ValueError("forgetting must lie in [0, 1]")
    times = X[:, time_dim]
    if not torch.isfinite(times).all() or (times[1:] < times[:-1]).any():
        raise ValueError("New observations must be chronologically ordered")
    with torch.no_grad():
        posterior = model.posterior(X, observation_noise=True)
        residuals, nlpd = predictive_residuals(Y, posterior.mean, posterior.variance)
    peak = 0.0
    for residual in residuals[:, 0].tolist():
        state, _ = state.update(residual, allowance=allowance, threshold=policy.retrain_threshold)
        peak = max(peak, state.positive, state.negative)
    count = observations_since_fit + len(X)
    action = policy.decide(peak, observations_since_fit=count)
    if action in ("window_refit", "full_refit"):
        if refit is None or history_X is None or history_Y is None:
            raise ValueError("Refit requires a factory and pre-batch observation history")
        if history_X.ndim != 2 or history_X.shape[-1] != X.shape[-1]:
            raise ValueError("History input dimension mismatch")
        if history_Y.shape != (len(history_X), 1):
            raise ValueError("History outcomes must align")
        if not torch.isfinite(history_X).all() or not torch.isfinite(history_Y).all():
            raise ValueError("History must be finite")
        if (history_X[:, time_dim] >= times[0]).any():
            raise ValueError("History must strictly precede the new batch")
        all_x = torch.cat((history_X, X))
        all_y = torch.cat((history_Y, Y))
        indices = temporal_window_indices(
            all_x[:, time_dim],
            as_of=float(times[-1]),
            max_count=window_size if action == "window_refit" else None,
        )
        updated = refit(all_x[indices], all_y[indices])
        if not isinstance(updated, StreamingVariationalGP) or updated is model:
            raise ValueError("Refit must return a new StreamingVariationalGP")
        model, state, count = updated, CUSUMState(), 0
    else:
        model.append_observations(X, Y, forgetting=forgetting if action == "forget" else 1.0)
    return AdaptiveUpdateResult(model, state, count, action, residuals, nlpd)
