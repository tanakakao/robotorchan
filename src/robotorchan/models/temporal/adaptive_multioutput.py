"""Channel-wise adaptive updates for independent streaming GPs."""

import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import torch
from botorch.models.model import ModelList
from torch import Tensor

from robotorchan.models.temporal.adaptive import adaptive_streaming_update
from robotorchan.models.temporal.streaming import StreamingVariationalGP
from robotorchan.temporal.drift import CUSUMState, RetrainingPolicy


@dataclass(frozen=True)
class MultioutputAdaptiveUpdateResult:
    """Independent channel diagnostics, actions and replacement model."""

    model: ModelList
    states: tuple[CUSUMState, ...]
    observations_since_fit: tuple[int, ...]
    actions: tuple[Literal["update", "forget", "window_refit", "full_refit", "skip"], ...]
    residuals: Tensor
    nlpd: Tensor


def adaptive_multioutput_streaming_update(
    model: ModelList,
    X: Tensor,
    Y: Tensor,
    *,
    policies: Sequence[RetrainingPolicy],
    states: Sequence[CUSUMState],
    observations_since_fit: Sequence[int],
    history_X: Tensor | None = None,
    history_Y: Tensor | None = None,
    refit: Callable[[int, Tensor, Tensor], StreamingVariationalGP] | None = None,
    window_size: int = 100,
    forgetting: float = 0.95,
    allowance: float = 0.5,
    time_dim: int = 0,
) -> MultioutputAdaptiveUpdateResult:
    """Execute channel-specific decisions without mutating the source ModelList.

    Missing outcomes are skipped per channel, including the count and CUSUM
    state. Windows count observed labels per channel. The supplied factory
    receives the output index and retained scalar training data. No elapsed
    discount is applied to entirely unobserved channels in this API.
    """
    if not isinstance(model, ModelList) or len(model.models) < 2:
        raise ValueError("Expected a multioutput ModelList")
    if not all(isinstance(member, StreamingVariationalGP) for member in model.models):
        raise ValueError("Expected streaming GP members")
    m = len(model.models)
    if X.ndim != 2 or not len(X) or not 0 <= time_dim < X.shape[-1]:
        raise ValueError("Expected nonempty matrix inputs and a valid time dimension")
    if Y.shape != (len(X), m) or not Y.is_floating_point() or torch.isinf(Y).any():
        raise ValueError("Expected aligned outcomes with optional NaN")
    if X.dtype != Y.dtype or X.device != Y.device or not torch.isfinite(X).all():
        raise ValueError("Inputs must be finite and match outcome dtype/device")
    if (X[1:, time_dim] < X[:-1, time_dim]).any():
        raise ValueError("New observations must be chronologically ordered")
    if not len(policies) == len(states) == len(observations_since_fit) == m:
        raise ValueError("Expected one policy, state and count per output")
    if any(count < 0 for count in observations_since_fit) or window_size < 1:
        raise ValueError("Invalid observation counts or window size")
    if not math.isfinite(forgetting) or not 0 <= forgetting <= 1:
        raise ValueError("forgetting must be in [0, 1]")
    if not math.isfinite(allowance) or allowance < 0:
        raise ValueError("allowance must be finite and nonnegative")
    if (history_X is None) != (history_Y is None):
        raise ValueError("Both history tensors must be supplied together")
    if history_X is not None and history_Y is not None:
        if (
            history_X.ndim != 2
            or history_X.shape[-1] != X.shape[-1]
            or history_Y.shape != (len(history_X), m)
        ):
            raise ValueError("History shape mismatch")
        if any(t.dtype != X.dtype or t.device != X.device for t in (history_X, history_Y)):
            raise ValueError("History dtype/device mismatch")
        if not torch.isfinite(history_X).all() or torch.isinf(history_Y).any():
            raise ValueError("History inputs must be finite and outcomes may contain NaN")
        if (history_X[:, time_dim] >= X[0, time_dim]).any():
            raise ValueError("History must strictly precede the new batch")

    members = []
    next_states = []
    counts = []
    actions = []
    residuals = torch.full_like(Y, float("nan"))
    nlpd = torch.full_like(Y, float("nan"))

    def refit_channel(i, x, y):
        if refit is None:
            raise ValueError("Refit requires a factory")
        replacement = refit(i, x, y)
        if any(replacement is member for member in model.models):
            raise ValueError("Refit must return a new streaming GP")
        return replacement

    for i, source in enumerate(model.models):
        member = deepcopy(source)
        observed = torch.isfinite(Y[:, i])
        if not observed.any():
            members.append(member)
            next_states.append(states[i])
            counts.append(observations_since_fit[i])
            actions.append("skip")
            continue
        hx, hy = None, None
        if history_X is not None and history_Y is not None:
            known = torch.isfinite(history_Y[:, i])
            hx, hy = history_X[known], history_Y[known, i : i + 1]
        result = adaptive_streaming_update(
            member,
            X[observed],
            Y[observed, i : i + 1],
            policy=policies[i],
            state=states[i],
            observations_since_fit=observations_since_fit[i],
            history_X=hx,
            history_Y=hy,
            refit=lambda x, y, i=i: refit_channel(i, x, y),
            window_size=window_size,
            forgetting=forgetting,
            allowance=allowance,
            time_dim=time_dim,
        )
        members.append(result.model)
        next_states.append(result.state)
        counts.append(result.observations_since_fit)
        actions.append(result.action)
        residuals[observed, i] = result.residuals[:, 0]
        nlpd[observed, i] = result.nlpd[:, 0]
    return MultioutputAdaptiveUpdateResult(
        ModelList(*members).eval(),
        tuple(next_states),
        tuple(counts),
        tuple(actions),
        residuals,
        nlpd,
    )
