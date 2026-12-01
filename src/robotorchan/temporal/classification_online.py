"""Prequential classification with delayed labels and adaptive model refits."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.models.classification.base import ClassificationModelMixin
from robotorchan.temporal.classification_forecast import classification_forecast
from robotorchan.temporal.classification_metrics import (
    TemporalClassificationMetrics,
    evaluate_classification_forecast,
)
from robotorchan.temporal.drift import CUSUMState, RetrainingPolicy


@dataclass(frozen=True)
class OnlineClassificationResult:
    probabilities: Tensor
    targets: Tensor
    prediction_rows: Tensor
    drift_scores: Tensor
    actions: tuple[str, ...]
    metrics: TemporalClassificationMetrics


def prequential_classification(
    X: Tensor,
    labels: Tensor,
    times: Tensor,
    *,
    initial_size: int,
    num_classes: int,
    fit_model: Callable[[Tensor, Tensor], ClassificationModelMixin],
    policy: RetrainingPolicy,
    available_times: Tensor | None = None,
    window_size: int = 32,
    allowance: float = 0.5,
    ordinal: bool = False,
) -> OnlineClassificationResult:
    """Predict each row before revealing its label and refit on available history.

    The callback constructs and fits a fresh classifier on selected rows.
    CUSUM monitors a centered Brier residual
    ||onehot(y)-p||² - (1-sum(p²)). Thresholds are empirical, not guarantees.
    The warning action (forget) triggers a window refit rather than Gaussian power-likelihood
    forgetting. No update is attempted using a Gaussian conjugate formula.
    """
    if (
        X.ndim != 2
        or not all(X.shape)
        or not X.is_floating_point()
        or not torch.isfinite(X).all()
        or times.shape != (len(X),)
        or times.device != X.device
        or not times.is_floating_point()
        or not torch.isfinite(times).all()
        or (times.diff() <= 0).any()
        or labels.shape != times.shape
        or labels.device != X.device
        or labels.dtype == torch.bool
        or labels.is_complex()
    ):
        raise ValueError("Expected aligned chronological classification data")
    if type(initial_size) is not int or not 1 <= initial_size < len(X):
        raise ValueError("initial_size must leave at least one prediction row")
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("num_classes must be at least two")
    if type(window_size) is not int or window_size < 1:
        raise ValueError("window_size must be positive")
    valid = ~torch.isnan(labels)
    y = labels[valid]
    if (
        not torch.isfinite(y).all()
        or (y < 0).any()
        or (y >= num_classes).any()
        or (y != y.long()).any()
    ):
        raise ValueError("Expected class indices or missing labels")
    available = times if available_times is None else available_times
    if (
        available.shape != times.shape
        or available.device != times.device
        or available.dtype != times.dtype
        or not torch.isfinite(available).all()
        or (available < times).any()
    ):
        raise ValueError("Availability cannot precede observation time")
    predictions = X.new_empty(len(X) - initial_size, num_classes)
    processed = torch.zeros(len(X), dtype=torch.bool, device=X.device)
    state = CUSUMState()
    model = None
    scores, actions = [], []
    since_fit = 0
    for i in range(initial_size, len(X)):
        rows = torch.arange(i, device=X.device)
        eligible = rows[valid[:i] & (available[:i] <= times[i])]
        resolved = eligible[(eligible >= initial_size) & ~processed[eligible]]
        resolved = resolved[torch.argsort(available[resolved], stable=True)]
        for j in resolved.tolist():
            p = predictions[j - initial_size]
            target = torch.nn.functional.one_hot(labels[j].long(), num_classes).to(p)
            residual = (target - p).square().sum() - (1 - p.square().sum())
            state, _ = state.update(
                float(residual), allowance=allowance, threshold=policy.retrain_threshold
            )
            processed[j] = True
            since_fit += 1
        score = max(state.positive, state.negative)
        action = policy.decide(score, observations_since_fit=since_fit)
        if model is None:
            action = "initial_fit"
        if action != "update":
            selected = eligible[-window_size:] if action in ("forget", "window_refit") else eligible
            if not len(selected):
                raise ValueError("No available labels for initial or adaptive fit")
            model = fit_model(X[selected].clone(), labels[selected].long().clone())
            if model.num_classes != num_classes:
                raise ValueError("Fitted classifier has an inconsistent class count")
            state = CUSUMState()
            since_fit = 0
        with torch.no_grad():
            predictions[i - initial_size] = classification_forecast(
                model, X[i : i + 1]
            ).probabilities[0]
        scores.append(score)
        actions.append(action)
    targets = labels[initial_size:].clone()
    metrics = evaluate_classification_forecast(
        predictions[:, None, :], targets[:, None], ordinal=ordinal
    )
    return OnlineClassificationResult(
        predictions,
        targets,
        torch.arange(initial_size, len(X), device=X.device),
        X.new_tensor(scores),
        tuple(actions),
        metrics,
    )
