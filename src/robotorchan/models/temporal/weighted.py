"""Temporal Gaussian power-likelihood conditioning through effective noise."""

import torch
from collections.abc import Callable

from gpytorch.kernels import Kernel
from gpytorch.means import Mean
from torch import Tensor

from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.temporal.online import (
    temporal_forgetting_weights,
    temporal_window_indices,
    weighted_observation_variance,
)


def make_temporal_weighted_gp(
    train_X: Tensor,
    train_Y: Tensor,
    train_Yvar: Tensor,
    *,
    as_of: float,
    half_life: float,
    time_dim: int = 0,
    max_count: int | None = None,
    max_age: float | None = None,
    min_weight: float = 1e-6,
    covar_module: Kernel | None = None,
    cat_dims: list[int] | None = None,
    mean_module: Mean | None = None,
    cont_kernel_factory: Callable[[torch.Size, int, list[int]], Kernel] | None = None,
) -> SingleTaskGP | MixedSingleTaskGP:
    """Construct a GP with Gaussian likelihood factors raised to time weights.

    For fixed observation variances, conditioning with variance r_i / w_i
    gives the same latent posterior as a likelihood factor raised to w_i.
    The native marginal likelihood differs by a parameter-independent
    constant when weights and original variances are fixed. Raw training
    variances of the returned model are effective, not physical, noise.
    Future prediction noise must be specified separately in physical units.
    """
    if train_X.ndim != 2 or not 0 <= time_dim < train_X.shape[-1]:
        raise ValueError("Expected matrix inputs and a valid time dimension")
    if train_Y.ndim != 2 or train_Y.shape[0] != len(train_X):
        raise ValueError("Expected aligned matrix outcomes")
    if train_Yvar.shape != train_Y.shape:
        raise ValueError("Observation variances must match outcomes")
    if any(t.dtype != train_X.dtype or t.device != train_X.device for t in (train_Y, train_Yvar)):
        raise ValueError("Training tensors must share dtype and device")
    if not 0 < min_weight <= 1:
        raise ValueError("min_weight must be in (0, 1]")
    times = train_X[:, time_dim]
    weights = temporal_forgetting_weights(times, as_of=as_of, half_life=half_life)
    indices = temporal_window_indices(times, as_of=as_of, max_count=max_count, max_age=max_age)
    indices = indices[weights[indices] >= min_weight]
    if not len(indices):
        raise ValueError("No retained observations with sufficient weight")
    X, Y, Yvar = train_X[indices], train_Y[indices], train_Yvar[indices]
    if not all(torch.isfinite(t).all() for t in (X, Y, Yvar)) or (Yvar <= 0).any():
        raise ValueError("Retained observations and positive variances must be finite")
    effective_noise = weighted_observation_variance(Yvar, weights[indices])
    if cat_dims:
        if covar_module is not None:
            raise ValueError("Mixed inputs require cont_kernel_factory, not covar_module")
        if time_dim in [dim % train_X.shape[-1] for dim in cat_dims]:
            raise ValueError("Time dimension must not be categorical")
        return MixedSingleTaskGP(
            X,
            Y,
            cat_dims=cat_dims,
            cont_kernel_factory=cont_kernel_factory,
            train_Yvar=effective_noise,
            outcome_transform=None,
            mean_module=mean_module,
        )
    if cont_kernel_factory is not None:
        raise ValueError("cont_kernel_factory requires categorical dimensions")
    return SingleTaskGP(
        X,
        Y,
        train_Yvar=effective_noise,
        covar_module=covar_module,
        outcome_transform=None,
        mean_module=mean_module,
    )
