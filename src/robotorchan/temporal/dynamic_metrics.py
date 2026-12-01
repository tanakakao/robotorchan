"""Dynamic regret metrics for changing objectives."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class DynamicRegret:
    """Per-evaluation and cumulative regret on an aligned evaluation clock."""

    instantaneous: Tensor
    cumulative: Tensor


def dynamic_regret(
    outcomes: Tensor,
    oracle: Tensor,
    *,
    maximize: bool = True,
) -> DynamicRegret:
    """Compare latent objective values against a same-time feasible oracle.

    The oracle must use the same decision domain and constraints. A finite
    grid oracle can be imperfect; negative gaps are rejected rather than
    silently clipped, except for floating-point roundoff. No time integral
    or budget normalization is implied by the cumulative evaluation sum.
    """
    if (
        outcomes.ndim != 1
        or not outcomes.numel()
        or oracle.shape != outcomes.shape
        or oracle.dtype != outcomes.dtype
        or oracle.device != outcomes.device
        or not outcomes.is_floating_point()
        or not torch.isfinite(outcomes).all()
        or not torch.isfinite(oracle).all()
    ):
        raise ValueError("Expected aligned finite floating-point objective vectors")
    gaps = oracle - outcomes if maximize else outcomes - oracle
    tolerance = (
        16 * torch.finfo(outcomes.dtype).eps * (1 + torch.maximum(outcomes.abs(), oracle.abs()))
    )
    if (gaps < -tolerance).any():
        raise ValueError("Oracle is worse than an evaluated objective")
    gaps = gaps.clamp_min(0)
    return DynamicRegret(gaps, gaps.cumsum(0))
