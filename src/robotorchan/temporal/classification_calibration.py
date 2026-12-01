"""Chronological calibration of categorical forecast probabilities."""

from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.models.classification.calibration.temperature import TemperatureScalingCalibrator
from robotorchan.temporal.classification_forecast import _check_probabilities


@dataclass(frozen=True)
class TemporalCalibrationResult:
    """Calibrated probabilities and per-origin, per-horizon calibration diagnostics."""

    probabilities: Tensor
    temperatures: Tensor
    count: Tensor


def rolling_temperature_calibration(
    probabilities: Tensor,
    targets: Tensor,
    origin_times: Tensor,
    target_times: Tensor,
    *,
    available_times: Tensor | None = None,
    min_count: int = 8,
    max_count: int | None = None,
    max_iter: int = 50,
) -> TemporalCalibrationResult:
    """Fit one temperature per horizon using only previously resolved forecasts.

    Inputs have shapes (origins, horizons, classes), (origins, horizons),
    (origins,), and (origins, horizons). A historical target can be used
    only when its availability time is no later than the current origin.
    Predictions must themselves have been generated without future leakage.
    Missing labels are ignored. Insufficient calibration data uses identity.
    This calibrates marginal predictive probabilities, not joint trajectories.
    """
    if (
        probabilities.ndim != 3
        or not all(probabilities.shape)
        or probabilities.shape[-1] < 2
        or targets.shape != probabilities.shape[:-1]
        or target_times.shape != targets.shape
        or origin_times.shape != (len(probabilities),)
        or targets.device != probabilities.device
        or targets.dtype == torch.bool
        or targets.is_complex()
    ):
        raise ValueError("Expected aligned chronological categorical forecasts")
    p = _check_probabilities(probabilities.detach(), tuple(probabilities.shape))
    for times in (origin_times, target_times):
        if (
            not times.is_floating_point()
            or times.device != p.device
            or times.dtype != origin_times.dtype
            or not torch.isfinite(times).all()
        ):
            raise ValueError("Expected finite aligned time tensors")
    if (origin_times.diff() <= 0).any() or (target_times <= origin_times[:, None]).any():
        raise ValueError("Forecast targets must follow strictly increasing origins")
    if (target_times.diff(dim=1) <= 0).any():
        raise ValueError("Target times must increase within each horizon")
    available = target_times if available_times is None else available_times
    if (
        available.shape != targets.shape
        or available.dtype != target_times.dtype
        or available.device != p.device
        or not torch.isfinite(available).all()
        or (available < target_times).any()
    ):
        raise ValueError("Availability cannot precede target times")
    if type(min_count) is not int or min_count < 1:
        raise ValueError("min_count must be positive")
    if max_count is not None and (type(max_count) is not int or max_count < min_count):
        raise ValueError("max_count must be at least min_count")
    if type(max_iter) is not int or max_iter < 1:
        raise ValueError("max_iter must be positive")
    valid = ~torch.isnan(targets)
    y = targets[valid]
    if (
        not torch.isfinite(y).all()
        or (y < 0).any()
        or (y >= p.shape[-1]).any()
        or (y != y.long()).any()
    ):
        raise ValueError("Targets must be class indices or NaN")
    calibrated = p.clone()
    temperatures = p.new_ones(p.shape[:-1])
    counts = torch.zeros_like(targets, dtype=torch.long)
    for i in range(len(p)):
        for h in range(p.shape[1]):
            eligible = valid[:i, h] & (available[:i, h] <= origin_times[i])
            rows = torch.where(eligible)[0]
            if max_count is not None:
                rows = rows[-max_count:]
            counts[i, h] = len(rows)
            if len(rows) < min_count:
                continue
            train_p = p[rows, h]
            train_y = targets[rows, h].long()
            with torch.enable_grad():
                calibrator = TemperatureScalingCalibrator().to(p)
                calibrator.fit(train_p, train_y, max_iter=max_iter)
            with torch.no_grad():
                temperature = calibrator.temperature
                candidate = calibrator(train_p)
                tiny = torch.finfo(p.dtype).tiny
                index = train_y[:, None]
                before = -train_p.gather(-1, index).clamp_min(tiny).log().mean()
                after = -candidate.gather(-1, index).clamp_min(tiny).log().mean()
                if torch.isfinite(temperature) and temperature > 0 and after <= before:
                    calibrated[i, h] = calibrator(p[i, h])
                    temperatures[i, h] = temperature
    return TemporalCalibrationResult(calibrated, temperatures, counts)
