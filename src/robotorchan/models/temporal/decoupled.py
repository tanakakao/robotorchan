"""Independent temporal GP models for partially resolved experiments."""

import math

from botorch.models import ModelListGP
from gpytorch.kernels import MaternKernel, ScaleKernel

from robotorchan.models.standard.multi_fidelity import (
    MixedSingleTaskMultiFidelityGP,
    SingleTaskMultiFidelityGP,
)
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory
from robotorchan.temporal.dynamic_history import select_dynamic_history
from robotorchan.temporal.kernels import make_temporal_kernel


def make_temporal_decoupled_model(
    history: TemporalEvaluationHistory,
    *,
    decision_time: float,
    fidelity_dims: tuple[int, ...] = (),
    cat_dims: tuple[int, ...] = (),
    time_lengthscale: float = 0.2,
    max_count: int | None = None,
    max_age: float | None = None,
) -> ModelListGP:
    """Build unfitted independent regression GPs on resolved output histories.

    Native data-fidelity kernels augment a separable spatial and temporal
    covariance. Fidelity and time are distinct coordinates. Each output
    requires at least one resolved observation; fit each member separately.
    With categorical designs and no fidelity dimensions, use Dynamic GP's
    time-aware native mixed covariance. With fidelity dimensions, native mixed
    multi-fidelity covariance treats time as an ordinary continuous coordinate.
    """
    d = history.X.shape[-1]
    time_dim = history.time_dim
    if history.fidelity_dim is not None and history.fidelity_dim not in fidelity_dims:
        raise ValueError("Output-specific fidelity must be included in fidelity_dims")
    if (
        len(set(fidelity_dims)) != len(fidelity_dims)
        or any(type(i) is not int or not 0 <= i < d for i in fidelity_dims)
        or time_dim in fidelity_dims
        or not math.isfinite(time_lengthscale)
        or time_lengthscale <= 0
    ):
        raise ValueError("Invalid fidelity dimensions or temporal lengthscale")
    if (
        any(type(i) is not int or not 0 <= i < d for i in cat_dims)
        or len(set(cat_dims)) != len(cat_dims)
        or time_dim in cat_dims
        or set(cat_dims) & set(fidelity_dims)
    ):
        raise ValueError("Categorical dimensions must exclude time and fidelity")
    spatial_dims = tuple(i for i in range(d) if i != time_dim and i not in fidelity_dims)
    if not spatial_dims:
        raise ValueError("At least one design dimension is required")
    models = []
    for output in range(history.Y.shape[1]):
        X, Y = history.training_data(output, decision_time)
        if not fidelity_dims:
            models.append(
                make_dynamic_gp(
                    X,
                    Y,
                    decision_time=decision_time,
                    time_dim=time_dim,
                    time_lengthscale=time_lengthscale,
                    max_count=max_count,
                    max_age=max_age,
                    cat_dims=list(cat_dims),
                )
            )
            continue
        rows = select_dynamic_history(
            X[:, time_dim], decision_time=decision_time, max_count=max_count, max_age=max_age
        ).indices
        X, Y = X[rows], Y[rows]
        fidelity = X[:, list(fidelity_dims)]
        if ((fidelity < 0) | (fidelity > 1)).any():
            raise ValueError("Data fidelities must be normalized to [0, 1]")
        if cat_dims:
            models.append(
                MixedSingleTaskMultiFidelityGP(
                    X, Y, cat_dims=list(cat_dims), data_fidelities=fidelity_dims
                )
            )
            continue
        spatial = ScaleKernel(
            MaternKernel(nu=2.5, active_dims=spatial_dims, ard_num_dims=len(spatial_dims))
        )
        temporal = make_temporal_kernel(
            "exponential", time_dim=time_dim, lengthscale=time_lengthscale
        ).base_kernel
        models.append(
            SingleTaskMultiFidelityGP(
                X,
                Y,
                data_fidelities=fidelity_dims,
                linear_truncated=False,
                covar_module=(spatial * temporal).to(X),
            )
        )
    return ModelListGP(*models)
