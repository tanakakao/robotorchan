"""State estimation diagnostics preserving prediction and analysis semantics."""

from __future__ import annotations

import torch

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._forecast import _channel, _interval
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._history import _axis
from robotorchan.visualization._render import render_plot


def _moments(result, times, state):
    predicted, filtered = result.predicted_mean, result.filtered_mean
    index = _channel(predicted, state)
    if filtered.shape != predicted.shape:
        raise ValueError("Predicted and filtered states must align.")
    n, d = predicted.shape
    axis = _axis(n, times)
    variances = []
    for cov in (result.predicted_covariance, result.filtered_covariance):
        if cov.shape != (n, d, d) or not torch.isfinite(cov).all():
            raise ValueError("Expected aligned finite state covariances.")
        var = cov[:, index, index]
        if (var < 0).any():
            raise ValueError("State variance must be nonnegative.")
        variances.append(var)
    return axis, index, predicted[:, index], filtered[:, index], *variances


def prepare_assimilation_data(result, times, *, state=None, interval=None, reference=None):
    """Compare predicted and filtered moments for one explicit state coordinate."""
    axis, index, predicted, filtered, prior, posterior = _moments(result, times, state)
    series = []
    for name, mean, variance in (
        ("Prediction", predicted, prior),
        ("Analysis", filtered, posterior),
    ):
        lower = upper = label = None
        if interval is not None:
            lower, upper = _interval(mean, variance, interval)
            label = f"{interval:g} marginal Gaussian interval"
        series.append(
            PlotSeries(name, axis, _vector(mean), lower=lower, upper=upper, interval_label=label)
        )
    if reference is not None:
        if reference.shape != predicted.shape or torch.isinf(reference).any():
            raise ValueError("Reference must align with the selected state.")
        valid = torch.isfinite(reference)
        if valid.any():
            series.append(
                PlotSeries(
                    "Reference state",
                    tuple(t for t, keep in zip(axis, valid.tolist(), strict=True) if keep),
                    _vector(reference[valid]),
                    kind="scatter",
                )
            )
    return PlotData(tuple(series), f"Assimilation: state {index}", "Time", "State value")


def plot_assimilation(result=None, times=None, *, data=None, **kwargs):
    """Render native filtering results; reference values must be in state coordinates."""
    preparation = {}
    for key in ("state", "interval", "reference"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if result is None or times is None:
            raise ValueError("Provide result and times, or prepared data.")
        data = prepare_assimilation_data(result, times, **preparation)
    elif result is not None or times is not None or preparation:
        raise ValueError("Prepared data cannot be combined with assimilation inputs.")
    return render_plot(data, **kwargs)


def prepare_assimilation_uncertainty_data(result, times, *, state=None, statistic="variance"):
    """Show marginal state uncertainty and signed reduction after analysis."""
    axis, index, _, _, prior, posterior = _moments(result, times, state)
    if statistic not in ("variance", "std"):
        raise ValueError("statistic must be variance or std.")
    if statistic == "std":
        prior, posterior = prior.sqrt(), posterior.sqrt()
    return PlotData(
        (
            PlotSeries("Prediction", axis, _vector(prior)),
            PlotSeries("Analysis", axis, _vector(posterior)),
            PlotSeries("Reduction", axis, _vector(prior - posterior)),
        ),
        f"Assimilation uncertainty: state {index}",
        "Time",
        statistic,
    )


def plot_assimilation_uncertainty(result=None, times=None, *, data=None, **kwargs):
    """Render uncertainty histories without modifying the filter result."""
    preparation = {}
    for key in ("state", "statistic"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if result is None or times is None:
            raise ValueError("Provide result and times, or prepared data.")
        data = prepare_assimilation_uncertainty_data(result, times, **preparation)
    elif result is not None or times is not None or preparation:
        raise ValueError("Prepared data cannot be combined with assimilation inputs.")
    return render_plot(data, **kwargs)
