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


def _posterior_draws(samples, *, trace=False):
    """Return chain-major draws and optional aligned final particle weights."""
    weights = None
    if hasattr(samples, "particles"):
        weights = getattr(samples, "weights", None)
        samples = samples.particles
        if not isinstance(weights, Tensor) or trace:
            raise ValueError("Expected weighted particles for a posterior summary.")
    else:
        samples = getattr(samples, "samples", samples)
    if not isinstance(samples, Tensor) or not samples.numel():
        raise ValueError("Expected nonempty posterior samples.")
    if samples.ndim == 2 and not trace:
        samples = samples.unsqueeze(0)
    elif samples.ndim != 3 or weights is not None:
        raise ValueError("Expected chains by draws by parameters.")
    if not samples.is_floating_point() or not torch.isfinite(samples).all():
        raise ValueError("Expected finite floating-point samples.")
    if weights is not None:
        if (
            weights.shape != samples.shape[1:2]
            or weights.device != samples.device
            or weights.dtype != samples.dtype
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("Expected aligned finite nonnegative weights with positive mass.")
        keep = weights > 0
        samples = samples[:, keep]
        weights = weights[keep].detach().cpu().double()
        weights = weights / weights.max()
        weights = weights / weights.sum()
    return samples, weights


def _parameter(draws, parameter):
    if type(parameter) is not int or not 0 <= parameter < draws.shape[-1]:
        raise ValueError("Invalid parameter index.")
    return draws[..., parameter]


def prepare_calibration_trace_data(samples, *, parameter=0):
    """Retain individual MCMC chains and their original draw order."""
    draws = _parameter(_posterior_draws(samples, trace=True)[0], parameter)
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
    """Empirical CDF of retained chains, equally weighted draws or final SMC particles."""
    samples, weights = _posterior_draws(samples)
    draws, order = _parameter(samples, parameter).detach().cpu().flatten().sort()
    if weights is None:
        probability = torch.arange(1, len(draws) + 1, dtype=torch.double) / len(draws)
    else:
        cumulative = weights[order].cumsum(0)
        draws, counts = torch.unique_consecutive(draws, return_counts=True)
        probability = cumulative[counts.cumsum(0) - 1] / cumulative[-1]
    return PlotData(
        (PlotSeries("Empirical CDF", _vector(draws), _vector(probability), kind="scatter"),),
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
