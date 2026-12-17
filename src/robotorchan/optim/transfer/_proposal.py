"""Shared target-data validation for transfer proposal helpers."""

import torch
from torch import Tensor


def validate_target_proposal(
    target_x: Tensor,
    target_y: Tensor,
    bounds: Tensor,
    *,
    min_observations: int,
    q: int,
    batch_strategy: str,
    mc_samples: int,
    raw_samples: int,
    num_restarts: int,
) -> int:
    """Validate common input and search contracts before fitting any target GP."""
    if target_x.ndim != 2 or target_x.shape[0] < min_observations:
        raise ValueError(f"target_x must have shape (n, d) with n >= {min_observations}")
    n, d = target_x.shape
    if target_y.shape not in ((n,), (n, 1)):
        raise ValueError("target_y must have shape (n,) or (n, 1)")
    if bounds.shape != (2, d) or not bool((bounds[0] < bounds[1]).all()):
        raise ValueError("bounds must have shape (2, d) with increasing limits")
    if not bool(torch.isfinite(target_x).all() and torch.isfinite(target_y).all()):
        raise ValueError("target observations must be finite")
    if not bool(torch.isfinite(bounds).all()):
        raise ValueError("bounds must be finite")
    if not bool(((target_x >= bounds[0]) & (target_x <= bounds[1])).all()):
        raise ValueError("target_x must lie within bounds")
    if batch_strategy not in ("sequential", "joint"):
        raise ValueError("batch_strategy must be 'sequential' or 'joint'")
    if type(mc_samples) is not int or mc_samples < 1:
        raise ValueError("mc_samples must be positive")
    if type(q) is not int or q < 1:
        raise ValueError("q must be positive")
    if any(type(count) is not int or count < 1 for count in (raw_samples, num_restarts)):
        raise ValueError("raw_samples and num_restarts must be positive")
    return n
