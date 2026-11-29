"""Structured and local GP construction using native covariance modules."""

from __future__ import annotations

import torch
from gpytorch.kernels import GridInterpolationKernel, Kernel, RBFKernel, ScaleKernel
from torch import Tensor

from robotorchan.models.standard.single_task import SingleTaskGP


def make_temporal_ski_gp(
    train_X: Tensor,
    train_Y: Tensor,
    *,
    grid_size: int,
    grid_bounds: tuple[float, float],
    time_dim: int = 0,
    base_kernel: Kernel | None = None,
) -> SingleTaskGP:
    """Construct an exact-likelihood GP with approximate temporal covariance.

    Bounds must cover training and intended query times. The supplied base
    kernel must be stationary and act on the single projected time coordinate.
    Other input coordinates are ignored by this time-only covariance.
    """
    if train_X.ndim != 2 or not 0 <= time_dim < train_X.shape[-1]:
        raise ValueError("Expected two-dimensional inputs and a valid time_dim")
    if grid_size < 4:
        raise ValueError("grid_size must be at least four")
    lo, hi = grid_bounds
    t = train_X[:, time_dim]
    if not lo < hi or not torch.isfinite(t).all() or not ((t >= lo) & (t <= hi)).all():
        raise ValueError("Training times must lie inside finite ordered grid bounds")
    if not torch.isfinite(torch.tensor([lo, hi], dtype=torch.double)).all():
        raise ValueError("Grid bounds must be finite")
    kernel = base_kernel if base_kernel is not None else RBFKernel()
    if not kernel.is_stationary:
        raise ValueError("SKI requires a stationary base kernel")
    covariance = ScaleKernel(
        GridInterpolationKernel(
            kernel,
            grid_size=grid_size,
            num_dims=1,
            grid_bounds=[grid_bounds],
            active_dims=(time_dim,),
        )
    ).to(train_X)
    return SingleTaskGP(train_X, train_Y, covar_module=covariance)


def temporal_local_indices(
    train_X: Tensor,
    *,
    center: float,
    size: int,
    time_dim: int = 0,
    cutoff: float | None = None,
) -> Tensor:
    """Select a fixed local training subset, optionally excluding future rows.

    The subset is chosen before fitting and remains fixed during acquisition
    optimization. Cutoff refers to observation time, not label availability.
    """
    if train_X.ndim != 2 or not 0 <= time_dim < train_X.shape[-1] or size < 1:
        raise ValueError("Invalid input shape, time dimension or subset size")
    times = train_X[:, time_dim]
    if not torch.isfinite(times).all():
        raise ValueError("Times must be finite")
    eligible = torch.arange(len(times), device=times.device)
    if cutoff is not None:
        eligible = eligible[times <= cutoff]
    if eligible.numel() == 0:
        raise ValueError("No eligible observations")
    order = torch.argsort((times[eligible] - center).abs(), stable=True)
    return eligible[order[:size]].sort().values
