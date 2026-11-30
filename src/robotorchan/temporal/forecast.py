"""Forecast adapters for fitted BoTorch models, preserving joint trajectories."""

from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor


@dataclass(frozen=True)
class ForecastResult:
    """Forecast moments and optional joint trajectory draws.

    Mean and variance have shape (..., horizon, channels). Samples have
    shape (draws, ..., horizon, channels). Variance is marginal; dependence
    across horizons and channels is represented by the joint samples.
    """

    mean: Tensor
    variance: Tensor
    samples: Tensor | None = None

    def quantiles(self, levels: Tensor) -> Tensor:
        """Empirical marginal quantiles; not a simultaneous prediction band."""
        if self.samples is None:
            raise ValueError("Forecast samples are required for empirical quantiles")
        if (
            levels.ndim != 1
            or not len(levels)
            or levels.dtype != self.samples.dtype
            or levels.device != self.samples.device
            or not torch.isfinite(levels).all()
            or (levels < 0).any()
            or (levels > 1).any()
        ):
            raise ValueError("Expected nonempty quantile levels in [0, 1]")
        return torch.quantile(self.samples, levels, dim=0)


def _validate_inputs(X: Tensor, num_samples: int) -> None:
    if (
        X.ndim < 2
        or not X.shape[-2]
        or not X.shape[-1]
        or not X.is_floating_point()
        or not torch.isfinite(X).all()
    ):
        raise ValueError("Expected finite floating (..., q, d) inputs")
    if type(num_samples) is not int or num_samples < 0:
        raise ValueError("num_samples must be a nonnegative integer")


def joint_forecast(
    model: Model,
    X: Tensor,
    *,
    num_samples: int = 0,
    observation_noise: bool | Tensor = False,
) -> ForecastResult:
    """Predict all future input rows jointly using the model's native posterior.

    X has shape (..., horizon, d). Its rows describe a complete future
    trajectory of known inputs; no future response is used. The caller
    specifies the times and covariates available at the forecast origin.
    """
    _validate_inputs(X, num_samples)
    posterior = model.posterior(X, observation_noise=observation_noise)
    samples = posterior.rsample(torch.Size([num_samples])) if num_samples else None
    return ForecastResult(posterior.mean, posterior.variance, samples)


def direct_forecast(
    model: Model,
    X: Tensor,
    *,
    horizons: int,
    channels: int = 1,
    num_samples: int = 0,
    observation_noise: bool | Tensor = False,
) -> ForecastResult:
    """Decode horizon-major multioutput direct NAR/NARX predictions.

    X has shape (..., origins, d); model outputs must be horizon-major,
    as in autoregressive_rows. Result moments have shape
    (..., origins, horizons, channels). Joint draws retain whatever
    dependence is represented by the underlying multioutput posterior.
    Independent horizon models do not acquire cross-horizon dependence
    merely by reshaping their predictions.
    """
    if type(horizons) is not int or type(channels) is not int or min(horizons, channels) < 1:
        raise ValueError("horizons and channels must be positive integers")
    result = joint_forecast(model, X, num_samples=num_samples, observation_noise=observation_noise)
    if result.mean.shape[-1] != horizons * channels:
        raise ValueError("Model outputs must equal horizons times channels")

    def reshape(tensor: Tensor) -> Tensor:
        return tensor.unflatten(-1, (horizons, channels))

    return ForecastResult(
        reshape(result.mean),
        reshape(result.variance),
        None if result.samples is None else reshape(result.samples),
    )


def scenario_forecast(
    model: Model,
    scenarios: Tensor,
    *,
    weights: Tensor | None = None,
    num_samples: int = 0,
    observation_noise: bool | Tensor = False,
) -> ForecastResult:
    """Integrate discrete future covariate trajectories as a mixture.

    scenarios has shape (s, horizon, d), one complete trajectory per
    scenario. A sample chooses one scenario for its entire horizon,
    then draws jointly from that posterior. Mixture marginal moments
    are analytic, while quantiles use actual mixture draws.
    """
    if scenarios.ndim != 3 or not len(scenarios):
        raise ValueError("Expected scenarios of shape (s, horizon, d)")
    _validate_inputs(scenarios, num_samples)
    s = len(scenarios)
    if weights is None:
        weights = scenarios.new_ones(s)
    if (
        weights.shape != (s,)
        or weights.dtype != scenarios.dtype
        or weights.device != scenarios.device
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or not torch.isfinite(weights.sum())
        or weights.sum() <= 0
    ):
        raise ValueError("Expected finite nonnegative scenario weights with positive sum")
    weights = weights / weights.sum()
    posteriors = [model.posterior(X, observation_noise=observation_noise) for X in scenarios]
    means = torch.stack([p.mean for p in posteriors])
    variances = torch.stack([p.variance for p in posteriors])
    w = weights.reshape(s, *([1] * (means.ndim - 1)))
    mean = (w * means).sum(0)
    variance = (w * (variances + (means - mean).square())).sum(0)
    samples = None
    if num_samples:
        labels = torch.multinomial(weights, num_samples, replacement=True)
        samples = means.new_empty((num_samples, *mean.shape))
        for i, posterior in enumerate(posteriors):
            mask = labels == i
            count = int(mask.sum())
            if count:
                samples[mask] = posterior.rsample(torch.Size([count]))
    return ForecastResult(mean, variance, samples)
