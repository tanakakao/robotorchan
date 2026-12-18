"""Structured and local GP construction using native covariance modules."""

from __future__ import annotations

from collections.abc import Callable

import gpytorch
import torch
from botorch.models.model import ModelList
from gpytorch.kernels import GridInterpolationKernel, Kernel, RBFKernel, ScaleKernel
from torch import Tensor

from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.models.standard.variational import (
    MixedSingleTaskVariationalGP,
    SingleTaskVariationalGP,
)


class TemporalSKIGP(SingleTaskGP):
    """SKI GP using the native non-LOVE predictive covariance path.

    The interpolated prediction strategy's fast variance cache can retain
    the initial test batch shape across calls with different t-batch sizes.
    Disable that optional approximation locally, not globally.
    """

    supports_fit = True

    def posterior(self, X, *args, **kwargs):
        with gpytorch.settings.fast_pred_var(False), gpytorch.settings.fast_pred_samples(False):
            return super().posterior(X, *args, **kwargs)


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
    return TemporalSKIGP(train_X, train_Y, covar_module=covariance)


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


def temporal_inducing_indices(
    train_X: Tensor,
    *,
    num_inducing: int,
    time_dim: int = 0,
) -> Tensor:
    """Select observed rows at evenly spaced ranks in chronological order.

    Rank spacing preserves observed combinations of covariates and covers
    the observation distribution rather than a uniform physical-time grid.
    """
    if train_X.ndim != 2 or not 0 <= time_dim < train_X.shape[-1]:
        raise ValueError("Expected two-dimensional inputs and a valid time_dim")
    n = train_X.shape[0]
    if not 1 <= num_inducing <= n:
        raise ValueError("num_inducing must be between one and the number of rows")
    if not torch.isfinite(train_X).all():
        raise ValueError("Inputs must be finite")
    order = torch.argsort(train_X[:, time_dim], stable=True)
    ranks = torch.linspace(0, n - 1, num_inducing, device=train_X.device)
    if num_inducing == 1:
        return order[n // 2 : n // 2 + 1]
    return order[ranks.round().long()]


def make_temporal_svgp(
    train_X: Tensor,
    train_Y: Tensor,
    *,
    num_inducing: int,
    time_dim: int = 0,
    covar_module: Kernel | None = None,
    cont_kernel_factory: Callable[[torch.Size, int, list[int]], Kernel] | None = None,
    learn_inducing_points: bool | None = None,
    cat_dims: list[int] | None = None,
) -> SingleTaskVariationalGP:
    """Construct a scalar variational GP with chronological inducing rows.

    All input dimensions remain available to the covariance module.
    Use the inherited fit(batch_size=...) for minibatch ELBO training.
    By default, continuous inducing points are trainable and mixed inducing
    rows are fixed to preserve categorical codes.
    """
    indices = temporal_inducing_indices(train_X, num_inducing=num_inducing, time_dim=time_dim)
    if train_Y.shape != (train_X.shape[0], 1):
        raise ValueError("Expected scalar outcomes of shape (n, 1)")
    if learn_inducing_points is None:
        learn_inducing_points = not bool(cat_dims)
    if cat_dims:
        if covar_module is not None:
            raise ValueError("Mixed inputs require cont_kernel_factory, not covar_module")
        if learn_inducing_points:
            raise ValueError(
                "Mixed inducing rows must remain fixed; set learn_inducing_points=False"
            )
        if time_dim in [dim % train_X.shape[-1] for dim in cat_dims]:
            raise ValueError("Time dimension must not be categorical")
        return MixedSingleTaskVariationalGP(
            train_X,
            train_Y,
            cat_dims=cat_dims,
            cont_kernel_factory=cont_kernel_factory,
            inducing_points=train_X[indices].detach().clone(),
            learn_inducing_points=False,
        )
    if cont_kernel_factory is not None:
        raise ValueError("cont_kernel_factory requires categorical dimensions")
    return SingleTaskVariationalGP(
        train_X,
        train_Y,
        inducing_points=train_X[indices].detach().clone(),
        covar_module=covar_module,
        learn_inducing_points=learn_inducing_points,
    )


def make_temporal_multioutput_svgp(
    train_X: Tensor,
    train_Y: Tensor,
    *,
    num_inducing: int,
    time_dim: int = 0,
    cat_dims: list[int] | None = None,
    learn_inducing_points: bool | None = None,
    cont_kernel_factory: Callable[[torch.Size, int, list[int]], Kernel] | None = None,
) -> ModelList:
    """Build independent scalar SVGPs with a native BoTorch joint interface.

    Fit each member using its fit method. Cross-output covariance is zero.
    """
    if train_Y.ndim != 2 or train_Y.shape[0] != train_X.shape[0] or train_Y.shape[1] < 2:
        raise ValueError("Expected outcomes of shape (n, m) with m >= 2")
    return ModelList(
        *(
            make_temporal_svgp(
                train_X,
                train_Y[:, i : i + 1],
                num_inducing=num_inducing,
                time_dim=time_dim,
                cat_dims=cat_dims,
                learn_inducing_points=learn_inducing_points,
                cont_kernel_factory=cont_kernel_factory,
            )
            for i in range(train_Y.shape[1])
        )
    )


def make_temporal_local_gp(
    train_X: Tensor,
    train_Y: Tensor,
    *,
    center: float,
    size: int,
    time_dim: int = 0,
    cutoff: float | None = None,
    train_Yvar: Tensor | None = None,
    covar_module: Kernel | None = None,
    cat_dims: list[int] | None = None,
    cont_kernel_factory: Callable[[torch.Size, int, list[int]], Kernel] | None = None,
) -> SingleTaskGP | MixedSingleTaskGP:
    """Build a native GP on a fixed temporal neighborhood of aligned observations."""
    indices = temporal_local_indices(
        train_X, center=center, size=size, time_dim=time_dim, cutoff=cutoff
    )
    if train_Y.ndim != 2 or train_Y.shape[0] != train_X.shape[0]:
        raise ValueError("Expected aligned outcomes of shape (n, m)")
    if train_Yvar is not None and train_Yvar.shape != train_Y.shape:
        raise ValueError("Observation variances must match outcomes")
    if cat_dims:
        if covar_module is not None:
            raise ValueError("Mixed inputs require cont_kernel_factory, not covar_module")
        if time_dim in [dim % train_X.shape[-1] for dim in cat_dims]:
            raise ValueError("Time dimension must not be categorical")
        return MixedSingleTaskGP(
            train_X[indices],
            train_Y[indices],
            cat_dims=cat_dims,
            train_Yvar=None if train_Yvar is None else train_Yvar[indices],
            cont_kernel_factory=cont_kernel_factory,
        )
    if cont_kernel_factory is not None:
        raise ValueError("cont_kernel_factory requires categorical dimensions")
    return SingleTaskGP(
        train_X[indices],
        train_Y[indices],
        train_Yvar=None if train_Yvar is None else train_Yvar[indices],
        covar_module=covar_module,
    )
