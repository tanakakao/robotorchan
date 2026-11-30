"""Independent output streaming GPs using BoTorch ModelList."""

from copy import deepcopy

import torch
from botorch.models.model import ModelList
from torch import Tensor

from robotorchan.models.standard.variational import SingleTaskVariationalGP
from robotorchan.models.temporal.streaming import StreamingVariationalGP


def make_multioutput_streaming_gp(model: ModelList) -> ModelList:
    """Compress fitted scalar SVGP members into independent streaming models."""
    if not isinstance(model, ModelList) or len(model.models) < 2:
        raise ValueError("Expected a ModelList with at least two scalar SVGPs")
    if not all(isinstance(member, SingleTaskVariationalGP) for member in model.models):
        raise ValueError("All members must be scalar SVGPs")
    return ModelList(*(StreamingVariationalGP(member) for member in model.models)).eval()


def update_multioutput_streaming_gp(
    model: ModelList,
    X: Tensor,
    Y: Tensor,
    *,
    forgetting: float = 1.0,
    Yvar: Tensor | None = None,
    weights: Tensor | None = None,
) -> ModelList:
    """Return updated independent members without mutating the source.

    NaN outcomes indicate unobserved channels. Discounting applies to
    every member, including channels with no newly observed outcomes.
    No cross-output covariance is learned. Observation rows are shared.
    """
    if not isinstance(model, ModelList) or len(model.models) < 2:
        raise ValueError("Expected a multioutput ModelList")
    if not all(isinstance(member, StreamingVariationalGP) for member in model.models):
        raise ValueError("All members must be streaming GPs")
    if X.ndim != 2 or not len(X) or Y.shape != (len(X), len(model.models)):
        raise ValueError("Expected aligned input and multioutput outcome matrices")
    if Y.dtype != X.dtype or Y.device != X.device or torch.isinf(Y).any():
        raise ValueError("Outcomes must match X and may contain NaN but not infinity")
    if Yvar is not None and Yvar.shape != Y.shape:
        raise ValueError("Yvar must match Y")
    if weights is not None and (
        weights.shape != (len(X),)
        or weights.dtype != X.dtype
        or weights.device != X.device
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or (weights > 1).any()
    ):
        raise ValueError("weights must be aligned finite values in [0, 1]")
    updated = deepcopy(model)
    for i, member in enumerate(updated.models):
        observed = torch.isfinite(Y[:, i])
        if observed.any():
            member.append_observations(
                X[observed],
                Y[observed, i : i + 1],
                forgetting=forgetting,
                Yvar=None if Yvar is None else Yvar[observed, i : i + 1],
                weights=None if weights is None else weights[observed],
            )
        else:
            # Zero-weight dummy row discounts existing information only.
            member.append_observations(
                X[:1], X.new_zeros(1, 1), forgetting=forgetting, weights=X.new_zeros(1)
            )
    return updated.eval()
