"""Explicit coordinate assembly for structured model inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor


def assemble_inputs(
    samples: Tensor,
    *,
    fixed: Mapping[int, float],
    variable_dims: Sequence[int],
) -> Tensor:
    """Insert fixed coordinates into samples without changing variable values.

    The two coordinate sets must partition the full input space. This is
    suitable for fixed categorical codes, fidelity, time or spatial coordinates.
    It does not infer model metadata or perturb any protected coordinate.
    """
    if (
        samples.ndim != 2
        or samples.shape[0] < 2
        or samples.shape[1] < 1
        or not samples.is_floating_point()
        or not torch.isfinite(samples).all()
    ):
        raise ValueError("Expected finite floating-point samples of shape [n >= 2, d >= 1].")
    dims = tuple(variable_dims)
    if len(dims) != samples.shape[1]:
        raise ValueError("variable_dims must match the sample columns.")
    all_dims = (*dims, *fixed)
    if any(type(i) is not int for i in all_dims) or sorted(all_dims) != list(range(len(all_dims))):
        raise ValueError("Variable and fixed coordinates must partition the full input space.")
    result = samples.new_empty((len(samples), len(all_dims)))
    result[:, list(dims)] = samples
    for i, value in fixed.items():
        result[:, i] = value
    if not torch.isfinite(result).all():
        raise ValueError("Fixed coordinates must be finite in the sample dtype.")
    return result
