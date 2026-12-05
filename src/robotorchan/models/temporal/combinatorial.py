"""Separable time and binary graph covariance for dynamic combinatorial BO."""

import math

import torch
from gpytorch.kernels import ScaleKernel
from torch import Tensor

from robotorchan.models.standard.combo import BinaryGraphDiffusionKernel
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.dynamic_history import select_dynamic_history
from robotorchan.temporal.kernels import make_temporal_kernel


class TemporalBinaryGraphGP(SingleTaskGP):
    """Scalar GP on one continuous time coordinate and binary decisions.

    The covariance is a scaled product of the existing binary graph
    diffusion kernel and an exponential temporal kernel. This is not
    full COMBO inference. Fit and posterior use the standard GP contract.
    """

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        *,
        time_dim: int = 0,
        train_Yvar: Tensor | None = None,
        time_lengthscale: float = 0.2,
    ) -> None:
        if (
            train_X.ndim != 2
            or not len(train_X)
            or train_X.shape[1] < 2
            or not train_X.is_floating_point()
            or type(time_dim) is not int
            or not 0 <= time_dim < train_X.shape[1]
            or train_Y.shape != (len(train_X), 1)
            or train_Y.dtype != train_X.dtype
            or train_Y.device != train_X.device
            or not torch.isfinite(train_X).all()
            or not torch.isfinite(train_Y).all()
        ):
            raise ValueError("Expected finite aligned scalar data and valid time coordinate")
        if not math.isfinite(time_lengthscale) or time_lengthscale <= 0:
            raise ValueError("Time lengthscale must be positive and finite")
        if train_Yvar is not None and (
            train_Yvar.shape != train_Y.shape
            or train_Yvar.dtype != train_X.dtype
            or train_Yvar.device != train_X.device
            or not torch.isfinite(train_Yvar).all()
            or (train_Yvar <= 0).any()
        ):
            raise ValueError("Expected aligned positive physical observation variances")
        binary_dims = tuple(i for i in range(train_X.shape[1]) if i != time_dim)
        binary = train_X[:, list(binary_dims)]
        if not ((binary == 0) | (binary == 1)).all():
            raise ValueError("All non-time coordinates must be binary")
        graph = BinaryGraphDiffusionKernel(len(binary_dims), active_dims=binary_dims)
        temporal = make_temporal_kernel(
            "exponential", time_dim=time_dim, lengthscale=time_lengthscale
        ).base_kernel
        covariance = ScaleKernel(graph * temporal).to(train_X)
        super().__init__(train_X, train_Y, train_Yvar=train_Yvar, covar_module=covariance)
        self.time_dim = time_dim
        self.binary_dims = binary_dims

    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform=None,
    ):
        if (
            X.ndim < 2
            or X.shape[-1] != len(self.binary_dims) + 1
            or not torch.isfinite(X).all()
        ):
            raise ValueError("Expected finite full-input query rows")
        binary = X[..., list(self.binary_dims)]
        if not ((binary == 0) | (binary == 1)).all():
            raise ValueError("All non-time query coordinates must be binary")
        return super().posterior(
            X,
            output_indices=output_indices,
            observation_noise=observation_noise,
            posterior_transform=posterior_transform,
        )


def make_temporal_binary_graph_gp(
    train_X: Tensor,
    train_Y: Tensor,
    *,
    decision_time: float,
    available_times: Tensor | None = None,
    time_dim: int = 0,
    train_Yvar: Tensor | None = None,
    time_lengthscale: float = 0.2,
    max_count: int | None = None,
    max_age: float | None = None,
    restart_time: float | None = None,
) -> TemporalBinaryGraphGP:
    """Build an unfitted graph GP using only observations available at the clock."""
    if (
        train_X.ndim != 2
        or not len(train_X)
        or not train_X.is_floating_point()
        or type(time_dim) is not int
        or not 0 <= time_dim < train_X.shape[1]
        or train_Y.shape != (len(train_X), 1)
        or train_Y.dtype != train_X.dtype
        or train_Y.device != train_X.device
    ):
        raise ValueError("Expected aligned scalar archive and valid time coordinate")
    if train_Yvar is not None and (
        train_Yvar.shape != train_Y.shape
        or train_Yvar.dtype != train_X.dtype
        or train_Yvar.device != train_X.device
    ):
        raise ValueError("Observation variances must align with archive")
    rows = select_dynamic_history(
        train_X[:, time_dim],
        decision_time=decision_time,
        available_times=available_times,
        max_count=max_count,
        max_age=max_age,
        restart_time=restart_time,
    ).indices
    return TemporalBinaryGraphGP(
        train_X[rows],
        train_Y[rows],
        time_dim=time_dim,
        train_Yvar=None if train_Yvar is None else train_Yvar[rows],
        time_lengthscale=time_lengthscale,
    )
