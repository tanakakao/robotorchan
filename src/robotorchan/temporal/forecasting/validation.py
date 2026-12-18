"""Rolling-origin backtesting with target availability and paired forecast origins."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import Tensor

from robotorchan.temporal.forecast import ForecastResult
from robotorchan.temporal.forecasting.metrics import ForecastMetrics, evaluate_forecast


@dataclass(frozen=True)
class RollingForecastResult:
    """Forecasts, aligned targets, origin indices and aggregate metrics."""

    origins: Tensor
    targets: Tensor
    forecast: ForecastResult
    metrics: ForecastMetrics


def rolling_forecast_backtest(
    times: Tensor,
    values: Tensor,
    *,
    origins: Sequence[int],
    horizons: int,
    predictor: Callable[[Tensor, Tensor, Tensor], ForecastResult],
    available_times: Tensor | None = None,
    interval: float = 0.95,
) -> RollingForecastResult:
    """Evaluate observation-step horizons on a single chronological series.

    The predictor receives only available historical timestamps and values,
    followed by the scheduled target timestamps (not target outcomes).
    Missing/unavailable historical observations are masked with NaN instead
    of compressing the time axis. The predictor must fit or update using
    only these inputs; externally fitted models and preprocessing are not
    checked. Future target timestamps are assumed known at each origin.
    """
    if (
        times.ndim != 1
        or values.ndim != 2
        or len(times) != len(values)
        or not len(times)
        or not values.shape[-1]
        or not times.is_floating_point()
        or times.dtype != values.dtype
        or times.device != values.device
        or not torch.isfinite(times).all()
        or torch.isinf(values).any()
        or (times[1:] <= times[:-1]).any()
    ):
        raise ValueError("Expected strictly increasing times and aligned floating values")
    if type(horizons) is not int or horizons < 1:
        raise ValueError("horizons must be a positive integer")
    if (
        not origins
        or any(type(i) is not int or i < 0 or i + horizons >= len(times) for i in origins)
        or any(a >= b for a, b in pairwise(origins))
    ):
        raise ValueError("Origins must be increasing indices with complete target horizons")
    available = times if available_times is None else available_times
    if (
        available.shape != times.shape
        or available.dtype != times.dtype
        or available.device != times.device
        or not torch.isfinite(available).all()
        or (available < times).any()
    ):
        raise ValueError("Availability must align and not precede observation times")
    means, variances, draws, targets = [], [], [], []
    sample_count = None
    for origin in origins:
        past = values[: origin + 1].clone()
        past[available[: origin + 1] > times[origin]] = torch.nan
        future = times[origin + 1 : origin + horizons + 1]
        result = predictor(times[: origin + 1].clone(), past, future.clone())
        shape = (horizons, values.shape[-1])
        if result.mean.shape != shape or result.variance.shape != shape:
            raise ValueError("Predictor must return (horizons, channels) moments")
        n = 0 if result.samples is None else len(result.samples)
        if sample_count is not None and n != sample_count:
            raise ValueError("Predictor must use the same sample count at each origin")
        sample_count = n
        means.append(result.mean.detach())
        variances.append(result.variance.detach())
        if result.samples is not None:
            if result.samples.shape != (n, *shape) or not n:
                raise ValueError("Unexpected predictor trajectory shape")
            draws.append(result.samples.detach())
        targets.append(values[origin + 1 : origin + horizons + 1].clone())
    forecast = ForecastResult(
        torch.stack(means),
        torch.stack(variances),
        torch.stack(draws, dim=1) if draws else None,
    )
    observed = torch.stack(targets)
    return RollingForecastResult(
        torch.tensor(origins, device=times.device),
        observed,
        forecast,
        evaluate_forecast(forecast, observed, interval=interval),
    )
