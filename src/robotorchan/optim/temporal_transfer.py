"""Transfer acquisition using a target-time posterior reference."""

import math
from collections.abc import Sequence

import torch
from botorch.models.model import Model
from torch import Tensor

from robotorchan.optim.transfer.taf_joint import qTransferAcquisitionFunction
from robotorchan.temporal.dynamic_history import select_dynamic_history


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


def temporal_transfer_weights(
    validation_X: Tensor,
    validation_Y: Tensor,
    predictions: Tensor,
    *,
    decision_time: float,
    available_times: Tensor | None = None,
    time_dim: int = 0,
    half_life: float = 0.2,
    temperature: float = 1.0,
    min_target_weight: float = 0.2,
) -> Tensor:
    """Weight historical out-of-sample source and target forecasts by recent loss.

    Predictions have shape (n, number of models), with target last.
    Each row must contain forecasts issued before observing that row's label.
    Temperature is in squared objective units. Never use fitted in-sample
    target predictions or hindsight source forecasts for this comparison.
    """
    if (
        validation_X.ndim != 2
        or not validation_X.is_floating_point()
        or type(time_dim) is not int
        or not 0 <= time_dim < validation_X.shape[-1]
        or validation_Y.shape != (len(validation_X), 1)
        or predictions.ndim != 2
        or predictions.shape[0] != len(validation_X)
        or predictions.shape[1] < 1
        or validation_Y.dtype != validation_X.dtype
        or predictions.dtype != validation_X.dtype
        or validation_Y.device != validation_X.device
        or predictions.device != validation_X.device
        or not math.isfinite(temperature)
        or temperature <= 0
        or not math.isfinite(min_target_weight)
        or not 0 <= min_target_weight <= 1
        or not math.isfinite(half_life)
        or half_life <= 0
    ):
        raise ValueError("Invalid validation data or transfer weight parameters")
    history = select_dynamic_history(
        validation_X[:, time_dim],
        decision_time=decision_time,
        available_times=available_times,
        half_life=half_life,
    )
    rows = history.indices
    errors = predictions[rows] - validation_Y[rows]
    if not torch.isfinite(errors).all():
        raise ValueError("Resolved forecast errors must be finite")
    # Normalize relative to the newest retained observation to avoid underflow.
    times = validation_X[rows, time_dim]
    age = times.max() - times
    recency = torch.exp2(-age / half_life)
    losses = (recency[:, None] * errors.square()).sum(0) / recency.sum()
    if not torch.isfinite(losses).all():
        raise ValueError("Forecast losses must be finite")
    weights = torch.softmax(-(losses - losses.min()) / temperature, dim=0)
    weights = weights * (1 - min_target_weight)
    weights[-1] += min_target_weight
    return weights.detach()
