"""Transfer acquisition using a target-time posterior reference."""

import math
from collections.abc import Sequence

import torch
from botorch.models.model import Model
from torch import Tensor

from robotorchan.optim.transfer.taf_joint import qTransferAcquisitionFunction


def make_temporal_taf(
    source_models: Sequence[Model],
    target_model: Model,
    weights: Tensor,
    reference_X: Tensor,
    *,
    target_time: float,
    decision_time: float,
    time_dim: int = 0,
    maximize: bool = True,
    mc_samples: int = 128,
) -> qTransferAcquisitionFunction:
    """Construct joint TAF with a target-time plug-in incumbent.

    Sources and target must share input coordinates and objective units.
    Fit all models on information available at decision_time beforehand.
    Reference inputs must be feasible at the target time; this function
    does not infer feasibility or calibrate source weights.
    Optimize with optimize_acqf_at_time. Cross-time pending improvement
    is not part of this acquisition's intended use.
    """
    if (
        reference_X.ndim != 2
        or not len(reference_X)
        or not reference_X.is_floating_point()
        or not torch.isfinite(reference_X).all()
        or type(time_dim) is not int
        or not 0 <= time_dim < reference_X.shape[-1]
        or not math.isfinite(target_time)
        or not math.isfinite(decision_time)
        or target_time < decision_time
    ):
        raise ValueError("Invalid reference inputs or clocks")
    if not (reference_X[:, time_dim] == reference_X.new_tensor(target_time)).all():
        raise ValueError("Reference inputs must share the target time")
    if weights.dtype != reference_X.dtype or weights.device != reference_X.device:
        raise ValueError("Weights must align with reference inputs")
    if target_model.num_outputs != 1:
        raise ValueError("Temporal TAF requires scalar output")
    with torch.no_grad():
        mean = target_model.posterior(reference_X).mean
        if mean.shape != (len(reference_X), 1) or not torch.isfinite(mean).all():
            raise ValueError("Expected finite scalar target reference means")
        incumbent = mean.max() if maximize else mean.min()
    return qTransferAcquisitionFunction(
        source_models,
        target_model,
        weights,
        best_f=incumbent.item(),
        maximize=maximize,
        mc_samples=mc_samples,
    )
