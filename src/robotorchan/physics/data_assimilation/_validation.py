"""Shared internal tensor checks for physical assimilation algorithms."""

import torch
from torch import Tensor


def check_aligned_tensor(value: Tensor, shape: tuple[int, ...], reference: Tensor) -> None:
    """Require finite values with the specified shape and reference dtype/device."""
    if (
        value.shape != shape
        or value.dtype != reference.dtype
        or value.device != reference.device
        or not torch.isfinite(value).all()
    ):
        raise ValueError("Expected finite aligned tensor.")
