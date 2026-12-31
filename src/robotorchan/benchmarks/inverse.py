"""Sample-based posterior comparisons for inverse benchmarks."""

import math

import torch
from torch import Tensor


def unbiased_mmd_squared(x: Tensor, y: Tensor, *, bandwidth: float) -> Tensor:
    """Unbiased squared Gaussian-kernel MMD from two independent sets of draws.

    Inputs are [draw, parameter] with at least two rows per set. Choose the
    kernel standard deviation independently of both samples. Finite estimates
    can be negative. Pairwise distance storage is quadratic in the draw count.
    """
    if type(bandwidth) not in (int, float) or not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Expected a positive finite bandwidth.")
    for values in (x, y):
        if (
            values.ndim != 2
            or len(values) < 2
            or not values.shape[1]
            or values.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(values).all()
        ):
            raise ValueError("Expected finite float32 or float64 matrices with at least two draws.")
    if x.shape[1] != y.shape[1] or x.dtype != y.dtype or x.device != y.device:
        raise ValueError("Expected matching parameters, dtype and device.")

    def average(distance):
        return torch.exp(-0.5 * (distance / bandwidth).square()).mean()

    # pdist contains each unordered off-diagonal pair exactly once.
    cross = torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")
    return average(torch.pdist(x)) + average(torch.pdist(y)) - 2 * average(cross)
