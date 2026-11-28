"""Past-only descriptive change scores for sequential observations."""

import math

import torch
from torch import Tensor


def rolling_mean_shift(values: Tensor, *, window: int, scale_floor: float = 1e-6) -> Tensor:
    """Compare adjacent historical windows using pooled standard deviations.

    At row i, both windows end at or before i. The first 2*window-1 scores
    are NaN, as are windows containing missing/nonfinite values. The score
    is an absolute standardized mean difference, not a p-value or alarm.
    Windows count observations, not elapsed time. Each column is independent.
    """
    if values.ndim != 2 or not values.is_floating_point():
        raise ValueError("values must be a floating tensor of shape (n, d)")
    if type(window) is not int or window < 2:
        raise ValueError("window must be an integer >= 2")
    if not 0 < scale_floor < float("inf"):
        raise ValueError("scale_floor must be finite and positive")
    result = torch.full_like(values, float("nan"))
    if len(values) < 2 * window:
        return result
    blocks = values.unfold(0, 2 * window, 1)
    left, right = blocks[..., :window], blocks[..., window:]
    pooled = ((left.var(dim=-1) + right.var(dim=-1)) / 2).sqrt()
    score = (right.mean(dim=-1) - left.mean(dim=-1)).abs() / pooled.clamp_min(scale_floor)
    result[2 * window - 1 :] = torch.where(torch.isfinite(blocks).all(dim=-1), score, float("nan"))
    return result


def elapsed_mean_shift(
    times: Tensor,
    values: Tensor,
    *,
    duration: float,
    available_times: Tensor | None = None,
    min_observations: int = 2,
    scale_floor: float = 1e-6,
) -> Tensor:
    """Compare consecutive elapsed-time windows at each observed time.

    For decision t use (t-2d, t-d] and (t-d, t], excluding observations
    unavailable at t. Nonfinite values are ignored per channel. Return NaN
    when either window has fewer than min_observations finite observations.
    Times must be strictly increasing. Scores are descriptive, not calibrated.
    """
    if times.ndim != 1 or not times.is_floating_point() or not torch.isfinite(times).all():
        raise ValueError("times must be a finite floating vector")
    if values.ndim != 2 or len(values) != len(times) or not values.is_floating_point():
        raise ValueError("values must be a floating tensor of shape (n, d)")
    if values.device != times.device:
        raise ValueError("times and values must be on the same device")
    if (times[1:] <= times[:-1]).any():
        raise ValueError("times must be strictly increasing")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if type(min_observations) is not int or min_observations < 2:
        raise ValueError("min_observations must be an integer >= 2")
    if not 0 < scale_floor < float("inf"):
        raise ValueError("scale_floor must be finite and positive")
    available = times if available_times is None else available_times
    if (
        available.shape != times.shape
        or available.device != times.device
        or not torch.isfinite(available).all()
        or (available < times).any()
    ):
        raise ValueError("availability must be finite, aligned and no earlier than observation")
    result = torch.full_like(values, float("nan"))
    for i, t in enumerate(times):
        known = available[: i + 1] <= t
        age = t - times[: i + 1]
        left = known & (age >= duration) & (age < 2 * duration)
        right = known & (age >= 0) & (age < duration)
        # Left is (t-2d, t-d]; right is (t-d, t].
        for j in range(values.shape[1]):
            column = values[: i + 1, j]
            finite = torch.isfinite(column)
            a = column[left & finite]
            b = column[right & finite]
            if len(a) >= min_observations and len(b) >= min_observations:
                pooled = ((a.var() + b.var()) / 2).sqrt().clamp_min(scale_floor)
                result[i, j] = (b.mean() - a.mean()).abs() / pooled
    return result
