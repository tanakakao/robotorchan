"""Categorical autoregression with explicit marginal or shared-function sampling."""

import math
from collections.abc import Sequence
from itertools import product

import torch
from torch import Tensor

from robotorchan.models.classification.base import ClassificationModelMixin
from robotorchan.temporal.classification_forecast import (
    ClassificationForecastResult,
    classification_forecast,
)


def recursive_classification_forecast(
    model: ClassificationModelMixin,
    history: Tensor,
    *,
    steps: int,
    response_lags: Sequence[int | float],
    future_features: Tensor | None = None,
    num_samples: int = 256,
    mode: str = "joint",
    encoding: str = "one_hot",
    max_joint_points: int = 2048,
    history_times: Tensor | None = None,
    target_times: Tensor | None = None,
    max_age: float | None = None,
) -> ClassificationForecastResult:
    """Generate discrete response paths from a fitted categorical transition model.

    Lag zero selects the latest label. Encoding is lag-major one-hot or
    integer index (the latter must be justified by the kernel/estimator).
    Future features are decision-aligned, available at the initial origin.
    Supply both time vectors for elapsed-time lags. Lag lookup is as-of
    the preceding decision time, with optional maximum additional age.

    Joint mode constructs a finite lattice of all possible lag states for
    each step, samples the native probability posterior on its unique
    inputs once per trajectory, then follows the sampled transitions.
    This preserves shared GP/ensemble function uncertainty, even when a
    lag state is revisited. It is exponential in the number of lags.
    Marginal mode instead integrates the classifier separately at every
    visited input, retaining label feedback but not shared epistemic paths.
    """
    if (
        history.ndim != 1
        or not len(history)
        or not history.is_floating_point()
        or not torch.isfinite(history).all()
        or (history != history.long()).any()
        or (history < 0).any()
        or (history >= model.num_classes).any()
    ):
        raise ValueError("Expected finite floating history of class indices")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("At least two label trajectories are required")
    if not response_lags or len(set(response_lags)) != len(response_lags):
        raise ValueError("Expected unique nonnegative lags")
    if (history_times is None) != (target_times is None):
        raise ValueError("Supply both history_times and target_times")
    elapsed = history_times is not None
    if elapsed:
        for times, size in ((history_times, len(history)), (target_times, steps)):
            if (
                times.shape != (size,)
                or times.dtype != history.dtype
                or times.device != history.device
                or not torch.isfinite(times).all()
                or (times.diff() <= 0).any()
            ):
                raise ValueError("Expected finite aligned increasing times")
        if target_times[0] <= history_times[-1]:
            raise ValueError("Target times must follow history")
        if any(not math.isfinite(lag) or lag < 0 for lag in response_lags):
            raise ValueError("Expected finite nonnegative elapsed lags")
        if max_age is not None and (not math.isfinite(max_age) or max_age < 0):
            raise ValueError("max_age must be finite and nonnegative")
    elif (
        any(type(lag) is not int or lag < 0 for lag in response_lags)
        or max(response_lags) >= len(history)
        or max_age is not None
    ):
        raise ValueError("Expected observation-step lags covered by history")
    if mode not in ("joint", "marginal") or encoding not in ("one_hot", "index"):
        raise ValueError("Unknown recursive mode or label encoding")
    if type(max_joint_points) is not int or max_joint_points < 1:
        raise ValueError("max_joint_points must be positive")
    if future_features is not None and (
        future_features.ndim != 2
        or len(future_features) != steps
        or future_features.dtype != history.dtype
        or future_features.device != history.device
        or not torch.isfinite(future_features).all()
    ):
        raise ValueError("Expected aligned finite future features")
    c = model.num_classes
    lags = history.new_tensor(response_lags)
    lag_indices = []
    for k in range(steps):
        if elapsed:
            known = torch.cat((history_times, target_times[:k]))
            requested = known[-1] - lags
            idx = torch.searchsorted(known, requested, right=True) - 1
            if (idx < 0).any():
                raise ValueError("Insufficient elapsed lag history")
            if max_age is not None and (requested - known[idx] > max_age).any():
                raise ValueError("Elapsed lag exceeds max_age")
        else:
            idx = len(history) + k - 1 - lags.long()
        lag_indices.append(idx)

    def features(states: Tensor, k: int) -> Tensor:
        x = states.to(history)
        if encoding == "one_hot":
            x = torch.nn.functional.one_hot(states.long(), num_classes=c).to(history)
            x = x.flatten(-2)
        if future_features is not None:
            x = torch.cat((x, future_features[k].expand(len(x), -1)), dim=-1)
        return x

    draws = None
    inverse = None
    if mode == "joint":
        n_states = c ** len(response_lags)
        if n_states * steps > max_joint_points:
            raise ValueError("Joint lattice exceeds max_joint_points; use marginal mode explicitly")
        states = torch.tensor(
            list(product(range(c), repeat=len(response_lags))), device=history.device
        )
        lattice = torch.cat([features(states, k) for k in range(steps)], dim=0)
        unique, inverse = torch.unique(lattice, dim=0, return_inverse=True)
        draws = classification_forecast(model, unique, num_samples=num_samples).probability_samples
        powers = torch.tensor(
            [c**i for i in reversed(range(len(response_lags)))], device=history.device
        )
        rows = torch.arange(num_samples, device=history.device)

    h = history.long().expand(num_samples, -1)
    probabilities, labels = [], []
    for k in range(steps):
        states = h[:, lag_indices[k]]
        if mode == "joint":
            index = (states * powers).sum(-1) + k * n_states
            p = draws[rows, inverse[index]]
        else:
            x = features(states, k)
            p = classification_forecast(model, x).probabilities
        label = torch.distributions.Categorical(probs=p).sample()
        probabilities.append(p)
        labels.append(label)
        h = torch.cat((h, label[:, None]), dim=-1)
    samples = torch.stack(probabilities, dim=1)
    # Conditional probabilities depend on sampled histories as well as the
    # function. Their variation is not purely epistemic in recursive mode.
    return ClassificationForecastResult(
        samples.mean(0), samples, torch.stack(labels, dim=1), recursive=True
    )
