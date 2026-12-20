"""Physical model and calibration diagnostics in explicit inference coordinates."""

from __future__ import annotations

import torch
from torch import Tensor

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._forecast import _interval
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._history import _axis
from robotorchan.visualization._render import render_plot


def prepare_physics_prediction_data(
    coordinates, physical: Tensor, corrected: Tensor, *, observed=None, variance=None, interval=None
):
    """Compare aligned physical and corrected predictions in original output units."""
    if physical.ndim != 1 or corrected.shape != physical.shape:
        raise ValueError("Expected aligned scalar predictions.")
    axis = _axis(len(physical), coordinates)
    lower = upper = label = None
    if interval is not None:
        if variance is None or variance.shape != corrected.shape:
            raise ValueError("An interval requires aligned corrected variance.")
        if not torch.isfinite(variance).all() or (variance < 0).any():
            raise ValueError("Variance must be finite and nonnegative.")
        lower, upper = _interval(corrected, variance, interval)
        label = f"{interval:g} marginal Gaussian interval"
    series = [
        PlotSeries("Physical model", axis, _vector(physical)),
        PlotSeries(
            "Corrected prediction",
            axis,
            _vector(corrected),
            lower=lower,
            upper=upper,
            interval_label=label,
        ),
    ]
    if observed is not None:
        if observed.shape != physical.shape or torch.isinf(observed).any():
            raise ValueError("Observations must align and may contain NaN only.")
        valid = torch.isfinite(observed)
        if valid.any():
            series.append(
                PlotSeries(
                    "Observed",
                    tuple(t for t, keep in zip(axis, valid.tolist(), strict=True) if keep),
                    _vector(observed[valid]),
                    kind="scatter",
                )
            )
    return PlotData(tuple(series), "Physical and corrected predictions", "Coordinate", "Value")


def plot_physics_prediction(
    coordinates=None, physical=None, corrected=None, *, data=None, **kwargs
):
    """Render physical and corrected predictions without fitting either model."""
    preparation = {}
    for key in ("observed", "variance", "interval"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if any(v is None for v in (coordinates, physical, corrected)):
            raise ValueError("Provide coordinates and predictions, or prepared data.")
        data = prepare_physics_prediction_data(coordinates, physical, corrected, **preparation)
    elif any(v is not None for v in (coordinates, physical, corrected)) or preparation:
        raise ValueError("Prepared data cannot be combined with prediction inputs.")
    return render_plot(data, **kwargs)


def prepare_physics_residual_data(
    coordinates, physical: Tensor, observed: Tensor, *, corrected=None
):
    """Show observed minus predicted residuals, retaining missingness."""
    if physical.ndim != 1 or observed.shape != physical.shape:
        raise ValueError("Expected aligned scalar predictions and observations.")
    axis = _axis(len(physical), coordinates)
    if not torch.isfinite(physical).all() or torch.isinf(observed).any():
        raise ValueError("Expected finite predictions and optional NaN observations.")
    valid = torch.isfinite(observed)
    if not valid.any():
        raise ValueError("No observations are available.")
    x = tuple(t for t, keep in zip(axis, valid.tolist(), strict=True) if keep)
    series = [
        PlotSeries("Zero", (axis[0], axis[-1]), (0.0, 0.0)),
        PlotSeries("Physical residual", x, _vector((observed - physical)[valid]), kind="scatter"),
    ]
    if corrected is not None:
        if corrected.shape != physical.shape or not torch.isfinite(corrected).all():
            raise ValueError("Corrected predictions must be aligned and finite.")
        series.append(
            PlotSeries(
                "Corrected residual", x, _vector((observed - corrected)[valid]), kind="scatter"
            )
        )
    return PlotData(tuple(series), "Physical prediction residuals", "Coordinate", "Residual")


def plot_physics_residual(coordinates=None, physical=None, observed=None, *, data=None, **kwargs):
    """Render signed physical and optional corrected residuals."""
    corrected = kwargs.pop("corrected", None)
    if data is None:
        if any(v is None for v in (coordinates, physical, observed)):
            raise ValueError("Provide coordinates, predictions and observations.")
        data = prepare_physics_residual_data(coordinates, physical, observed, corrected=corrected)
    elif any(v is not None for v in (coordinates, physical, observed, corrected)):
        raise ValueError("Prepared data cannot be combined with residual inputs.")
    return render_plot(data, **kwargs)


def _draws(samples, parameter):
    if hasattr(samples, "samples"):
        samples = samples.samples
    if samples.ndim != 3 or not samples.numel():
        raise ValueError("Expected chains by draws by parameters.")
    if not samples.is_floating_point() or not torch.isfinite(samples).all():
        raise ValueError("Expected finite floating-point samples.")
    if not 0 <= parameter < samples.shape[-1]:
        raise ValueError("Invalid parameter index.")
    return samples[..., parameter]


def prepare_calibration_trace_data(samples, *, parameter=0):
    """Retain individual MCMC chains and their original draw order."""
    draws = _draws(samples, parameter)
    axis = _axis(draws.shape[1], None)
    series = tuple(PlotSeries(f"Chain {i}", axis, _vector(row)) for i, row in enumerate(draws))
    return PlotData(series, f"Calibration trace: parameter {parameter}", "Draw", "Value")


def plot_calibration_trace(samples=None, *, data=None, **kwargs):
    """Render retained MCMC chains without resampling."""
    parameter = kwargs.pop("parameter", None)
    if data is None:
        if samples is None:
            raise ValueError("Provide samples or prepared data.")
        data = prepare_calibration_trace_data(
            samples, parameter=0 if parameter is None else parameter
        )
    elif samples is not None or parameter is not None:
        raise ValueError("Prepared data cannot be combined with samples.")
    return render_plot(data, **kwargs)


def prepare_parameter_posterior_data(samples, *, parameter=0):
    """Display the empirical marginal CDF of retained calibration draws."""
    draws = _draws(samples, parameter).flatten().sort().values
    probability = torch.arange(1, len(draws) + 1, dtype=draws.dtype, device=draws.device)
    return PlotData(
        (
            PlotSeries(
                "Empirical CDF", _vector(draws), _vector(probability / len(draws)), kind="scatter"
            ),
        ),
        f"Parameter {parameter} posterior",
        "Inference coordinate",
        "Cumulative probability",
    )


def plot_parameter_posterior(samples=None, *, data=None, **kwargs):
    """Render empirical marginal posterior probabilities in inference coordinates."""
    parameter = kwargs.pop("parameter", None)
    if data is None:
        if samples is None:
            raise ValueError("Provide samples or prepared data.")
        data = prepare_parameter_posterior_data(
            samples, parameter=0 if parameter is None else parameter
        )
    elif samples is not None or parameter is not None:
        raise ValueError("Prepared data cannot be combined with samples.")
    return render_plot(data, **kwargs)


def prepare_identifiability_data(result):
    """Show native local sensitivity singular values, without inferring global identifiability."""
    values = result.singular_values
    if values.ndim != 1 or not len(values) or (values < 0).any():
        raise ValueError("Expected nonnegative singular values.")
    return PlotData(
        (PlotSeries("Singular values", _axis(len(values), None), _vector(values)),),
        f"Local identifiability (rank={result.rank})",
        "Singular value index",
        "Singular value",
    )


def plot_identifiability(result=None, *, data=None, **kwargs):
    """Render a native calibration identifiability diagnostic."""
    if data is None:
        if result is None:
            raise ValueError("Provide result or prepared data.")
        data = prepare_identifiability_data(result)
    elif result is not None:
        raise ValueError("Prepared data cannot be combined with a result.")
    return render_plot(data, **kwargs)
