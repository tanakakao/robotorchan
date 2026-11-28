"""Past-only descriptive change scores for sequential observations."""

import torch
from torch import Tensor


def rolling_mean_shift(
    values: Tensor, *, window: int, scale_floor: float = 1e-6
) -> Tensor:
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
    result[2 * window - 1 :] = torch.where(
        torch.isfinite(blocks).all(dim=-1), score, float("nan")
    )
    return result
