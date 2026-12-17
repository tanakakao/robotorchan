"""Time-varying Gaussian regression for dynamic optimization."""

import math
from collections.abc import Callable

import torch
from botorch.models.transforms.outcome import OutcomeTransform
from botorch.utils.types import DEFAULT, _DefaultType
from gpytorch.kernels import Kernel, MaternKernel, ScaleKernel
from gpytorch.means import Mean
from torch import Tensor

from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.temporal.dynamic_history import select_dynamic_history
from robotorchan.temporal.kernels import make_temporal_kernel
from robotorchan.temporal.online import weighted_observation_variance


def make_dynamic_gp(
    train_X: Tensor,
    train_Y: Tensor,
    *,
    decision_time: float,
    time_dim: int = 0,
    available_times: Tensor | None = None,
    train_Yvar: Tensor | None = None,
    time_lengthscale: float = 0.2,
    max_count: int | None = None,
    max_age: float | None = None,
    restart_time: float | None = None,
    half_life: float | None = None,
    cat_dims: list[int] | None = None,
    mean_module: Mean | None = None,
    outcome_transform: OutcomeTransform | _DefaultType | None = DEFAULT,
    covar_module: Kernel | None = None,
    cont_kernel_factory: Callable[[torch.Size, int, list[int]], Kernel] | None = None,
) -> SingleTaskGP | MixedSingleTaskGP:
    """Construct an unfitted scalar GP on available history only.

    Continuous inputs use a spatial Matern-5/2 times temporal exponential
    kernel. The latter is the continuous-time stationary OU covariance.
    Its lengthscale is initialized, not fixed. Mixed inputs use the native
    mixed sum/product covariance with spatial Matern-5/2 times OU continuous
    components and a time-independent categorical main effect.
    Supply covar_module for continuous inputs or the native cont_kernel_factory
    for mixed inputs to customize covariance. time_lengthscale initializes the
    default OU components, not caller-supplied kernels.
    Discounting requires physical, known Gaussian observation variances.
    No future outcome is read, and fit remains the caller's responsibility.
    A supplied mean must be in model output units; use outcome_transform=None
    for physical units. Discounting always uses untransformed outcomes.
    """
    if (
        train_X.ndim != 2
        or train_X.shape[-1] < 2
        or not train_X.is_floating_point()
        or type(time_dim) is not int
        or not 0 <= time_dim < train_X.shape[-1]
        or train_Y.shape != (len(train_X), 1)
        or train_Y.dtype != train_X.dtype
        or train_Y.device != train_X.device
    ):
        raise ValueError("Expected aligned scalar regression data and valid time column")
    if not math.isfinite(time_lengthscale) or time_lengthscale <= 0:
        raise ValueError("time_lengthscale must be positive and finite")
    if train_Yvar is not None and (
        train_Yvar.shape != train_Y.shape
        or train_Yvar.dtype != train_X.dtype
        or train_Yvar.device != train_X.device
    ):
        raise ValueError("Observation variance must align with outcomes")
    if half_life is not None and outcome_transform is not DEFAULT and outcome_transform is not None:
        raise ValueError("Discounting requires untransformed outcomes")
    if half_life is not None and train_Yvar is None:
        raise ValueError("Discounting requires known physical observation variances")
    d = train_X.shape[-1]
    cats = list(cat_dims or [])
    if any(type(i) is not int or not -d <= i < d for i in cats):
        raise ValueError("Invalid categorical dimension")
    cats = [i % d for i in cats]
    if len(set(cats)) != len(cats) or time_dim in cats:
        raise ValueError("Time must be continuous and categorical dimensions unique")
    if cats and covar_module is not None:
        raise ValueError("Mixed inputs require cont_kernel_factory, not covar_module")
    if not cats and cont_kernel_factory is not None:
        raise ValueError("cont_kernel_factory requires categorical dimensions")
    history = select_dynamic_history(
        train_X[:, time_dim],
        decision_time=decision_time,
        available_times=available_times,
        max_count=max_count,
        max_age=max_age,
        restart_time=restart_time,
        half_life=half_life,
    )
    rows = history.indices
    X, Y = train_X[rows], train_Y[rows]
    Yvar = None if train_Yvar is None else train_Yvar[rows]
    if not torch.isfinite(X).all() or not torch.isfinite(Y).all():
        raise ValueError("Retained inputs and outcomes must be finite")
    if Yvar is not None and (not torch.isfinite(Yvar).all() or (Yvar <= 0).any()):
        raise ValueError("Retained physical observation variance must be positive and finite")
    if half_life is not None:
        # Reuse the already resolved history and its weights; no second window.
        keep = history.weights >= 1e-6
        if not keep.any():
            raise ValueError("No retained observations with sufficient weight")
        X, Y = X[keep], Y[keep]
        Yvar = weighted_observation_variance(Yvar[keep], history.weights[keep])
        outcome_transform = None
    covariance = covar_module
    if not cats and covariance is None:
        dims = tuple(i for i in range(d) if i != time_dim)
        spatial = ScaleKernel(MaternKernel(nu=2.5, active_dims=dims, ard_num_dims=len(dims)))
        temporal = make_temporal_kernel(
            "exponential", time_dim=time_dim, lengthscale=time_lengthscale
        ).base_kernel
        covariance = (spatial * temporal).to(X)
    if cats:
        if cont_kernel_factory is None:
            cont_kernel_factory = _dynamic_continuous_kernel_factory(time_dim, time_lengthscale)
        return MixedSingleTaskGP(
            X,
            Y,
            cat_dims=cats,
            train_Yvar=Yvar,
            cont_kernel_factory=cont_kernel_factory,
            mean_module=mean_module,
            outcome_transform=outcome_transform,
        )
    return SingleTaskGP(
        X,
        Y,
        train_Yvar=Yvar,
        covar_module=covariance,
        mean_module=mean_module,
        outcome_transform=outcome_transform,
    )


def _dynamic_continuous_kernel_factory(
    time_dim: int, time_lengthscale: float
) -> Callable[[torch.Size, int, list[int]], Kernel]:
    """Build fresh native continuous kernels for each mixed covariance term."""

    def factory(batch_shape: torch.Size, ard_num_dims: int, active_dims: list[int]) -> Kernel:
        if time_dim not in active_dims or ard_num_dims != len(active_dims):
            raise ValueError("Expected continuous time coordinate in mixed kernel")
        temporal = make_temporal_kernel(
            "exponential",
            time_dim=time_dim,
            lengthscale=time_lengthscale,
            batch_shape=batch_shape,
        ).base_kernel
        spatial_dims = tuple(dim for dim in active_dims if dim != time_dim)
        if not spatial_dims:
            return temporal
        spatial = MaternKernel(
            nu=2.5,
            active_dims=spatial_dims,
            ard_num_dims=len(spatial_dims),
            batch_shape=batch_shape,
        )
        return spatial * temporal

    return factory
