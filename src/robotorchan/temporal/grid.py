"""Observed space-time pairs to a Cartesian grid without imputation."""

from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.temporal.axis import validate_times


@dataclass(frozen=True)
class SpaceTimeGrid:
    """Unique spatial rows, sorted times, and NaN-masked grid outcomes."""

    X: Tensor
    T: Tensor
    Y: Tensor
    spatial_rows: Tensor
    time_rows: Tensor


def space_time_grid(space: Tensor, times: Tensor, values: Tensor) -> SpaceTimeGrid:
    """Build an exact coordinate grid for native LatentKroneckerGP.

    Each observation has a spatial coordinate, time and scalar outcome.
    Coordinates are matched exactly, never rounded or interpolated.
    Duplicate coordinate pairs are rejected rather than silently averaged.
    NaN outcomes are missing. Entirely unobserved grid rows/columns are
    rejected; prediction-only coordinates belong in the posterior query.
    """
    validate_times(times)
    if (
        space.ndim != 2
        or not space.shape[1]
        or len(space) != len(times)
        or values.shape != times.shape
        or space.dtype != times.dtype
        or values.dtype != times.dtype
        or space.device != times.device
        or values.device != times.device
        or not torch.isfinite(space).all()
        or torch.isinf(values).any()
    ):
        raise ValueError("space, times and values must align; only values may contain NaN")
    X, spatial_rows = torch.unique(space, dim=0, sorted=True, return_inverse=True)
    T, time_rows = torch.unique(times, sorted=True, return_inverse=True)
    ids = spatial_rows * len(T) + time_rows
    if torch.unique(ids).numel() != ids.numel():
        raise ValueError("duplicate space-time coordinate pairs are not supported")
    Y = values.new_full((len(X), len(T)), float("nan"))
    Y[spatial_rows, time_rows] = values
    observed = torch.isfinite(Y)
    if not observed.any(dim=0).all() or not observed.any(dim=1).all():
        raise ValueError("each grid axis coordinate must have at least one observation")
    return SpaceTimeGrid(X, T[:, None], Y, spatial_rows, time_rows)
