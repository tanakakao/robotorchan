"""Independent temporal regression and categorical observation models."""

import math
from collections.abc import Sequence
from typing import Literal

import torch
from gpytorch.kernels import MaternKernel, ScaleKernel

from robotorchan.models.classification.binary.standard.multi_fidelity import (
    MultiFidelityBinaryGPClassifier,
)
from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.multiclass.standard.multi_fidelity import (
    MultiFidelityMulticlassGPClassifier,
    MultiFidelityOrdinalGPClassifier,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.models.heterogeneous import HeterogeneousModel
from robotorchan.models.standard.multi_fidelity import SingleTaskMultiFidelityGP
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
    fidelity_dims: tuple[int, ...] = (),
    time_lengthscale: float = 0.2,
    max_count: int | None = None,
    max_age: float | None = None,
    max_inducing: int = 32,
) -> HeterogeneousModel:
    """Build unfitted children using only resolved labels of each output.

    Categorical children retain their native observation probability contracts.
    Their covariance is spatial Matern times temporal exponential, augmented
    by native data-fidelity kernels when fidelity_dims are explicitly supplied.
    """
    m = history.Y.shape[1]
    if len(families) != m or len(num_classes) != m:
        raise ValueError("Specify observation family and class count for every output")
    if history.fidelity_dim is not None and history.fidelity_dim not in fidelity_dims:
        raise ValueError("Output-specific fidelity must be included in fidelity_dims")
    if (
        type(max_inducing) is not int
        or max_inducing < 1
        or not math.isfinite(time_lengthscale)
        or time_lengthscale <= 0
    ):
        raise ValueError("Invalid inducing count or temporal lengthscale")
    time_dim = history.time_dim
    d = history.X.shape[-1]
    if (
        len(set(fidelity_dims)) != len(fidelity_dims)
        or any(type(i) is not int or not 0 <= i < d for i in fidelity_dims)
        or time_dim in fidelity_dims
    ):
        raise ValueError("Invalid fidelity dimensions")
    spatial_dims = tuple(i for i in range(d) if i != time_dim and i not in fidelity_dims)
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
        if family == "regression" and not fidelity_dims:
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
        if fidelity_dims:
            fidelity = X[:, list(fidelity_dims)]
            if ((fidelity < 0) | (fidelity > 1)).any():
                raise ValueError("Data fidelities must be normalized to [0, 1]")
        spatial = ScaleKernel(
            MaternKernel(nu=2.5, active_dims=spatial_dims, ard_num_dims=len(spatial_dims))
        )
        temporal = make_temporal_kernel(
            "exponential", time_dim=time_dim, lengthscale=time_lengthscale
        ).base_kernel
        covariance = (spatial * temporal).to(X)
        if family == "regression":
            models.append(
                SingleTaskMultiFidelityGP(
                    X,
                    Y,
                    data_fidelities=fidelity_dims,
                    linear_truncated=False,
                    covar_module=covariance,
                )
            )
            continue
        if (Y.round() != Y).any() or (Y < 0).any() or (classes <= Y).any():
            raise ValueError("Resolved categorical labels must be valid integer class indices")
        order = torch.argsort(X[:, time_dim])
        indices = torch.linspace(0, len(X) - 1, min(len(X), max_inducing), device=X.device)
        inducing = X[order[indices.round().long()]].clone()
        if fidelity_dims:
            kwargs = {
                "data_fidelities": fidelity_dims,
                "covar_module": covariance,
                "inducing_points": inducing,
                "learn_inducing_points": False,
            }
            if family == "binary":
                child = MultiFidelityBinaryGPClassifier(X, Y, **kwargs)
            elif family == "multiclass":
                child = MultiFidelityMulticlassGPClassifier(
                    X, Y.long(), num_classes=classes, **kwargs
                )
            else:
                child = MultiFidelityOrdinalGPClassifier(X, Y.long(), num_classes=classes, **kwargs)
        elif family == "binary":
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
