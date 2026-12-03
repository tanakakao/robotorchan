"""Independent temporal regression and categorical observation models."""

import math
from collections.abc import Sequence
from typing import Literal

import torch
from gpytorch.kernels import MaternKernel, ScaleKernel

from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.models.heterogeneous import HeterogeneousModel
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory
from robotorchan.temporal.dynamic_history import select_dynamic_history
from robotorchan.temporal.kernels import make_temporal_kernel

TemporalObservationFamily = Literal["regression", "binary", "multiclass", "ordinal"]


def make_temporal_heterogeneous_model(
    history: TemporalEvaluationHistory,
    *,
    decision_time: float,
    families: Sequence[TemporalObservationFamily],
    num_classes: Sequence[int | None],
    time_lengthscale: float = 0.2,
    max_count: int | None = None,
    max_age: float | None = None,
    max_inducing: int = 32,
) -> HeterogeneousModel:
    """Build unfitted children using only resolved labels of each output.

    Categorical children retain their native observation probability contracts.
    Their covariance is spatial Matern times temporal exponential. Fidelity
    kernels for categorical outputs are not inferred from fidelity coordinates.
    """
    m = history.Y.shape[1]
    if len(families) != m or len(num_classes) != m:
        raise ValueError("Specify observation family and class count for every output")
    if history.output_fidelities is not None:
        raise NotImplementedError("Heterogeneous output-specific fidelity kernels are unsupported")
    if (
        type(max_inducing) is not int
        or max_inducing < 1
        or not math.isfinite(time_lengthscale)
        or time_lengthscale <= 0
    ):
        raise ValueError("Invalid inducing count or temporal lengthscale")
    time_dim = history.time_dim
    spatial_dims = tuple(i for i in range(history.X.shape[-1]) if i != time_dim)
    if not spatial_dims:
        raise ValueError("At least one non-time input is required")
    models = []
    for j, (family, classes) in enumerate(zip(families, num_classes, strict=True)):
        if family not in ("regression", "binary", "multiclass", "ordinal"):
            raise ValueError("Unknown observation family")
        if family == "regression" and classes is not None:
            raise ValueError("Regression requires num_classes=None")
        if family == "binary" and (type(classes) is not int or classes != 2):
            raise ValueError("Binary classification requires two classes")
        if family in ("multiclass", "ordinal") and (type(classes) is not int or classes < 3):
            raise ValueError("Multiclass and ordinal outputs require at least three classes")
        X, Y = history.training_data(j, decision_time)
        if family == "regression":
            models.append(
                make_dynamic_gp(
                    X,
                    Y,
                    decision_time=decision_time,
                    time_dim=time_dim,
                    time_lengthscale=time_lengthscale,
                    max_count=max_count,
                    max_age=max_age,
                )
            )
            continue
        rows = select_dynamic_history(
            X[:, time_dim], decision_time=decision_time, max_count=max_count, max_age=max_age
        ).indices
        X, Y = X[rows], Y[rows]
        if (Y.round() != Y).any() or (Y < 0).any() or (classes <= Y).any():
            raise ValueError("Resolved categorical labels must be valid integer class indices")
        spatial = ScaleKernel(
            MaternKernel(nu=2.5, active_dims=spatial_dims, ard_num_dims=len(spatial_dims))
        )
        temporal = make_temporal_kernel(
            "exponential", time_dim=time_dim, lengthscale=time_lengthscale
        ).base_kernel
        covariance = (spatial * temporal).to(X)
        order = torch.argsort(X[:, time_dim])
        indices = torch.linspace(0, len(X) - 1, min(len(X), max_inducing), device=X.device)
        inducing = X[order[indices.round().long()]].clone()
        if family == "binary":
            child = BinarySingleTaskGPClassifier(
                X, Y, covar_module=covariance, inducing_points=inducing
            )
        elif family == "multiclass":
            child = MulticlassSingleTaskGPClassifier(
                X, Y.long(), num_classes=classes, covar_module=covariance, inducing_points=inducing
            )
        else:
            child = OrdinalSingleTaskGPClassifier(
                X, Y.long(), num_classes=classes, covar_module=covariance, inducing_points=inducing
            )
        models.append(child)
    return HeterogeneousModel(*models)
