"""Rolling-origin classification evaluation without future labels."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import Tensor

from robotorchan.temporal.classification_forecast import (
    ClassificationForecastResult,
    _check_probabilities,
)
from robotorchan.temporal.classification_metrics import (
    TemporalClassificationMetrics,
    evaluate_classification_forecast,
)


@dataclass(frozen=True)
class RollingClassificationResult:
    origins: Tensor
    targets: Tensor
    probabilities: Tensor
    metrics: TemporalClassificationMetrics


def rolling_classification_backtest(
    times: Tensor,
    labels: Tensor,
    *,
    origins: Sequence[int],
    horizons: int,
    num_classes: int,
    predictor: Callable[[Tensor, Tensor, Tensor], ClassificationForecastResult],
    available_times: Tensor | None = None,
    ordinal: bool = False,
    n_bins: int = 10,
) -> RollingClassificationResult:
    """Pass only available historical labels and scheduled future timestamps.

    Labels are zero-based class indices, with NaN allowed. Unavailable
    history is masked, preserving observation-step alignment. The caller
    fits models, feature transforms and calibration inside each origin.
    """
    if (
        times.ndim != 1
        or not len(times)
        or labels.shape != times.shape
        or labels.device != times.device
        or not times.is_floating_point()
        or not torch.isfinite(times).all()
        or (times.diff() <= 0).any()
        or labels.dtype == torch.bool
        or labels.is_complex()
    ):
        raise ValueError("Expected chronological times and aligned scalar labels")
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("num_classes must be at least two")
    observed = labels[~torch.isnan(labels)] if labels.is_floating_point() else labels
    if (
        not torch.isfinite(observed).all()
        or (observed < 0).any()
        or (observed >= num_classes).any()
        or (observed != observed.long()).any()
    ):
        raise ValueError("Labels must be class indices or NaN")
    if type(horizons) is not int or horizons < 1:
        raise ValueError("horizons must be a positive integer")
    if (
        not origins
        or any(type(i) is not int or i < 0 or i + horizons >= len(times) for i in origins)
        or any(a >= b for a, b in pairwise(origins))
    ):
        raise ValueError("Origins must be increasing indices with complete horizons")
    available = times if available_times is None else available_times
    if (
        available.shape != times.shape
        or available.dtype != times.dtype
        or available.device != times.device
        or not torch.isfinite(available).all()
        or (available < times).any()
    ):
        raise ValueError("Availability must align and not precede observation times")
    probabilities, targets = [], []
    for origin in origins:
        past = labels[: origin + 1].to(times).clone()
        past[available[: origin + 1] > times[origin]] = torch.nan
        future = times[origin + 1 : origin + horizons + 1]
        result = predictor(times[: origin + 1].clone(), past, future.clone())
        p = _check_probabilities(result.probabilities, (horizons, num_classes))
        probabilities.append(p.detach())
        targets.append(labels[origin + 1 : origin + horizons + 1].clone())
    p = torch.stack(probabilities)
    y = torch.stack(targets)
    metrics = evaluate_classification_forecast(p, y, ordinal=ordinal, n_bins=n_bins)
    return RollingClassificationResult(torch.tensor(origins, device=times.device), y, p, metrics)
