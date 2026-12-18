"""Recursive forecasting under discrete future covariate trajectories."""

from collections.abc import Sequence

import torch
from botorch.models.model import Model
from torch import Tensor

from robotorchan.temporal.forecast import ForecastResult
from robotorchan.temporal.forecasting.recursive import recursive_forecast


def recursive_scenario_forecast(
    model: Model,
    history: Tensor,
    scenarios: Tensor,
    *,
    response_lags: Sequence[int | float],
    num_samples: int = 256,
    weights: Tensor | None = None,
    observation_noise: bool = True,
    history_times: Tensor | None = None,
    target_times: Tensor | None = None,
    max_age: float | None = None,
    covariance_layout: str = "point_major",
    sample_batch_size: int | None = None,
) -> ForecastResult:
    """Sample a complete covariate scenario once per recursive trajectory.

    scenarios is (scenarios, steps, covariate_features). The returned
    moments are Monte Carlo estimates, including uncertainty due to GP
    recursion and scenario selection. Each scenario must be available
    or specified at the forecast origin, not constructed from test labels.
    """
    if (
        scenarios.ndim != 3
        or not all(scenarios.shape)
        or scenarios.dtype != history.dtype
        or scenarios.device != history.device
        or not scenarios.is_floating_point()
        or not torch.isfinite(scenarios).all()
    ):
        raise ValueError("Expected finite aligned (scenarios, steps, features)")
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("At least two trajectory draws are required")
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
        raise ValueError("Expected finite nonnegative scenario weights with positive sum")
    labels = torch.multinomial(weights, num_samples, replacement=True)
    samples = history.new_empty(num_samples, scenarios.shape[1], history.shape[-1])
    for i, features in enumerate(scenarios):
        mask = labels == i
        count = int(mask.sum())
        if count:
            forecast = recursive_forecast(
                model,
                history,
                steps=len(features),
                response_lags=response_lags,
                future_features=features,
                num_samples=count,
                observation_noise=observation_noise,
                history_times=history_times,
                target_times=target_times,
                max_age=max_age,
                covariance_layout=covariance_layout,
                sample_batch_size=sample_batch_size,
            )
            samples[mask] = forecast.samples
    return ForecastResult(samples.mean(0), samples.var(0, unbiased=False), samples)
