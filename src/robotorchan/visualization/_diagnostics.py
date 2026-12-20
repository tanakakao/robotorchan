"""Regression diagnostics from predictions or native posterior moments."""

from __future__ import annotations

import torch
from torch import Tensor

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _inputs, _output, _posterior, _vector
from robotorchan.visualization._render import render_plot


def _paired(actual, predicted):
    if actual.ndim == 2 and actual.shape[-1] == 1:
        actual = actual[:, 0]
    if predicted.ndim == 2 and predicted.shape[-1] == 1:
        predicted = predicted[:, 0]
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.numel():
        raise ValueError("Provide nonempty aligned scalar observations and predictions.")
    if not torch.isfinite(actual).all() or not torch.isfinite(predicted).all():
        raise ValueError("Observations and predictions must be finite.")
    return actual.to(predicted), predicted


@torch.no_grad()
def prepare_regression_predictions(model, X: Tensor, Y: Tensor, *, output_index=None):
    """Evaluate native posterior means and select one matching observed output."""
    _inputs(X, 0)
    predicted = _output(_posterior(model, X, False).mean, len(X), output_index)
    if Y.ndim == 1:
        actual = Y
    else:
        actual = _output(Y, len(X), output_index)
    return _paired(actual, predicted)


def prepare_predicted_vs_actual_data(actual: Tensor, predicted: Tensor) -> PlotData:
    """Prepare observed-versus-predicted scatter and the identity reference."""
    actual, predicted = _paired(actual, predicted)
    lo = min(float(actual.min()), float(predicted.min()))
    hi = max(float(actual.max()), float(predicted.max()))
    return PlotData(
        (
            PlotSeries("Identity", (lo, hi), (lo, hi)),
            PlotSeries("Predictions", _vector(actual), _vector(predicted), kind="scatter"),
        ),
        "Predicted vs actual",
        "Actual",
        "Predicted",
    )


def prepare_residuals_data(actual: Tensor, predicted: Tensor) -> PlotData:
    """Prepare residuals (actual minus predicted) against fitted values."""
    actual, predicted = _paired(actual, predicted)
    lo, hi = float(predicted.min()), float(predicted.max())
    return PlotData(
        (
            PlotSeries("Zero", (lo, hi), (0.0, 0.0)),
            PlotSeries(
                "Residuals", _vector(predicted), _vector(actual - predicted), kind="scatter"
            ),
        ),
        "Residual diagnostics",
        "Predicted",
        "Actual - predicted",
    )


def _regression_plot(prepare, actual, predicted, model, X, Y, output_index, data, kwargs):
    if data is None:
        if model is not None:
            if actual is not None or predicted is not None or X is None or Y is None:
                raise ValueError("Provide model, X and Y, or actual and predicted values.")
            actual, predicted = prepare_regression_predictions(
                model, X, Y, output_index=output_index
            )
        elif actual is None or predicted is None or X is not None or Y is not None:
            raise ValueError("Provide model, X and Y, or actual and predicted values.")
        data = prepare(actual, predicted)
    elif any(v is not None for v in (actual, predicted, model, X, Y, output_index)):
        raise ValueError("Prepared data cannot be combined with prediction inputs.")
    return render_plot(data, **kwargs)


def plot_predicted_vs_actual(
    actual=None,
    predicted=None,
    *,
    model=None,
    X=None,
    Y=None,
    output_index=None,
    data=None,
    **kwargs,
):
    """Draw a regression parity plot without fitting a model."""
    return _regression_plot(
        prepare_predicted_vs_actual_data, actual, predicted, model, X, Y, output_index, data, kwargs
    )


def plot_residuals(
    actual=None,
    predicted=None,
    *,
    model=None,
    X=None,
    Y=None,
    output_index=None,
    data=None,
    **kwargs,
):
    """Draw residuals from held-out or training predictions."""
    return _regression_plot(
        prepare_residuals_data, actual, predicted, model, X, Y, output_index, data, kwargs
    )


def prepare_calibration_data(actual: Tensor, lower: Tensor, upper: Tensor, levels: Tensor):
    """Compare empirical coverage of supplied marginal intervals to nominal levels.

    Bounds must have shape (n_levels, n_observations). No distributional
    assumption is made; callers supply intervals from their chosen posterior.
    """
    if actual.ndim != 1 or not actual.numel():
        raise ValueError("actual must be a nonempty vector.")
    if levels.ndim != 1 or not levels.numel():
        raise ValueError("levels must be a nonempty vector.")
    if not ((levels > 0) & (levels < 1)).all() or (levels[1:] <= levels[:-1]).any():
        raise ValueError("Levels must increase strictly inside (0, 1).")
    if lower.shape != (len(levels), len(actual)) or upper.shape != lower.shape:
        raise ValueError("Bounds must have shape n_levels by n_observations.")
    if not all(torch.isfinite(v).all() for v in (actual, lower, upper)):
        raise ValueError("Observations and bounds must be finite.")
    if (lower > upper).any():
        raise ValueError("Lower bounds must not exceed upper bounds.")
    actual = actual.to(lower)
    coverage = ((lower <= actual) & (actual <= upper)).to(torch.float64).mean(-1)
    return PlotData(
        (
            PlotSeries("Ideal", (0.0, 1.0), (0.0, 1.0)),
            PlotSeries("Coverage", _vector(levels), _vector(coverage), kind="scatter"),
        ),
        "Marginal interval calibration",
        "Nominal coverage",
        "Empirical coverage",
    )


def plot_calibration(actual=None, lower=None, upper=None, levels=None, *, data=None, **kwargs):
    """Render empirical interval coverage or redraw prepared data."""
    inputs = (actual, lower, upper, levels)
    if data is None:
        if any(v is None for v in inputs):
            raise ValueError("Provide actual, lower, upper and levels.")
        data = prepare_calibration_data(*inputs)
    elif any(v is not None for v in inputs):
        raise ValueError("Prepared data cannot be combined with interval inputs.")
    return render_plot(data, **kwargs)
