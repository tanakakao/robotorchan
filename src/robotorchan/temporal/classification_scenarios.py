"""Classification under uncertain future covariate trajectories."""

from collections.abc import Sequence

import torch
from torch import Tensor

from robotorchan.models.classification.base import ClassificationModelMixin
from robotorchan.temporal.classification_forecast import (
    ClassificationForecastResult,
    classification_forecast,
)
from robotorchan.temporal.classification_recursive import recursive_classification_forecast


def _scenario_weights(scenarios: Tensor, weights: Tensor | None) -> Tensor:
    if (
        scenarios.ndim != 3
        or not all(scenarios.shape)
        or not scenarios.is_floating_point()
        or not torch.isfinite(scenarios).all()
    ):
        raise ValueError("Expected finite (scenarios, horizons, features)")
    if weights is None:
        weights = scenarios.new_ones(len(scenarios))
    if (
        weights.shape != (len(scenarios),)
        or weights.dtype != scenarios.dtype
        or weights.device != scenarios.device
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or not torch.isfinite(weights.sum())
        or weights.sum() <= 0
    ):
        raise ValueError("Expected aligned nonnegative weights with positive finite sum")
    return weights / weights.sum()


def scenario_classification_forecast(
    model: ClassificationModelMixin,
    scenarios: Tensor,
    *,
    weights: Tensor | None = None,
    num_samples: int = 0,
    sample_labels: bool = False,
    mode: str = "joint",
) -> ClassificationForecastResult:
    """Integrate a discrete distribution over complete future input paths.

    With no samples, compute exact mixture weights over marginal predictions.
    With samples, choose one scenario per path. Joint mode uses the native
    probability sampling API; marginal mode supports deterministic non-GP
    models and assumes conditional label independence within each scenario.
    Scenario variation is not purely epistemic.
    """
    w = _scenario_weights(scenarios, weights)
    if type(num_samples) is not int or num_samples < 0:
        raise ValueError("num_samples must be nonnegative")
    if sample_labels and not num_samples:
        raise ValueError("Label sampling requires probability samples")
    if mode not in ("joint", "marginal"):
        raise ValueError("Unknown scenario sampling mode")
    means = torch.stack([classification_forecast(model, x).probabilities for x in scenarios])
    mean = (w[:, None, None] * means).sum(0)
    if not num_samples:
        return ClassificationForecastResult(mean, scenario_mixture=True)
    selected = torch.multinomial(w, num_samples, replacement=True)
    samples = mean.new_empty(num_samples, *mean.shape)
    for i, x in enumerate(scenarios):
        mask = selected == i
        count = int(mask.sum())
        if count:
            if mode == "joint":
                result = classification_forecast(model, x, num_samples=count)
                samples[mask] = result.probability_samples
            else:
                samples[mask] = means[i]
    labels = torch.distributions.Categorical(probs=samples).sample() if sample_labels else None
    return ClassificationForecastResult(mean, samples, labels, scenario_mixture=True)


def recursive_scenario_classification_forecast(
    model: ClassificationModelMixin,
    history: Tensor,
    scenarios: Tensor,
    *,
    response_lags: Sequence[int | float],
    weights: Tensor | None = None,
    num_samples: int = 256,
    mode: str = "joint",
    encoding: str = "one_hot",
    max_joint_points: int = 2048,
    history_times: Tensor | None = None,
    target_times: Tensor | None = None,
    max_age: float | None = None,
) -> ClassificationForecastResult:
    """Sample a complete environment trajectory, then propagate discrete labels."""
    w = _scenario_weights(scenarios, weights)
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("At least two paths are required")
    selected = torch.multinomial(w, num_samples, replacement=True)
    h = scenarios.shape[1]
    samples = history.new_empty(num_samples, h, model.num_classes)
    labels = torch.empty(num_samples, h, dtype=torch.long, device=history.device)
    for i, x in enumerate(scenarios):
        mask = selected == i
        count = int(mask.sum())
        if count:
            result = recursive_classification_forecast(
                model,
                history,
                steps=h,
                response_lags=response_lags,
                future_features=x,
                num_samples=max(count, 2),
                mode=mode,
                encoding=encoding,
                max_joint_points=max_joint_points,
                history_times=history_times,
                target_times=target_times,
                max_age=max_age,
            )
            samples[mask] = result.probability_samples[:count]
            labels[mask] = result.label_samples[:count]
    return ClassificationForecastResult(
        samples.mean(0), samples, labels, recursive=True, scenario_mixture=True
    )
