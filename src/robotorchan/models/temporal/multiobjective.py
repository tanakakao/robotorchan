"""Independent temporal outcome GPs for native multiobjective acquisitions."""

from copy import deepcopy

import torch
from botorch.models import ModelListGP
from torch import Tensor

from robotorchan.models.temporal.dynamic import make_dynamic_gp


def make_dynamic_model_list(
    train_X: Tensor,
    train_Y: Tensor,
    *,
    decision_time: float,
    train_Yvar: Tensor | None = None,
    **history_options,
) -> ModelListGP:
    """Build unfitted independent temporal GPs for aligned continuous outcomes.

    Columns can represent objectives or outcome constraints. All columns
    share the row-availability schedule. Partially observed or independently
    arriving outcomes require a different data contract. No cross-output
    covariance is inferred. Fit each member with its existing fit method.
    Supplied mean, covariance and outcome-transform modules are copied per
    output to preserve independence; kernel factories must build fresh modules.
    """
    if train_Y.ndim != 2 or train_Y.shape[0] != len(train_X) or train_Y.shape[1] < 2:
        raise ValueError("Expected at least two aligned outcome columns")
    if train_Yvar is not None and (
        train_Yvar.shape != train_Y.shape
        or train_Yvar.dtype != train_Y.dtype
        or train_Yvar.device != train_Y.device
    ):
        raise ValueError("Observation variances must align with outcomes")
    return ModelListGP(
        *(
            make_dynamic_gp(
                train_X,
                train_Y[:, i : i + 1],
                decision_time=decision_time,
                train_Yvar=None if train_Yvar is None else train_Yvar[:, i : i + 1],
                **{
                    key: deepcopy(value) if isinstance(value, torch.nn.Module) else value
                    for key, value in history_options.items()
                },
            )
            for i in range(train_Y.shape[1])
        )
    )


def temporal_reference_outcomes(model: ModelListGP, reference_X: Tensor) -> Tensor:
    """Posterior means at a caller-provided same-time reference design.

    These are model estimates, not observed outcomes or an oracle Pareto
    front. Suitable for plug-in noiseless hypervolume improvement only.
    """
    if reference_X.ndim != 2 or not len(reference_X):
        raise ValueError("Expected a nonempty two-dimensional reference design")
    if not torch.isfinite(reference_X).all():
        raise ValueError("Reference inputs must be finite")
    with torch.no_grad():
        return model.posterior(reference_X).mean.detach()
