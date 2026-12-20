"""Forecast and additive component diagnostics in explicit time coordinates."""

from __future__ import annotations

from statistics import NormalDist

import torch
from torch import Tensor

from robotorchan.temporal.decomposition import additive_component_posterior
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _inputs, _vector
from robotorchan.visualization._history import _axis
from robotorchan.visualization._render import render_plot


def _channel(values, channel):
    if values.ndim != 2 or not values.numel():
        raise ValueError("Select one origin and batch; expected horizon by channel.")
    if channel is None:
        if values.shape[-1] != 1:
            raise ValueError("Specify channel for multi-channel forecasts.")
        channel = 0
    if not 0 <= channel < values.shape[-1]:
        raise ValueError("Invalid channel.")
    return channel


def _interval(mean, variance, interval):
    if not 0 < interval < 1:
        raise ValueError("interval must be between zero and one.")
    width = NormalDist().inv_cdf((1 + interval) / 2) * variance.clamp_min(0).sqrt()
    return _vector(mean - width), _vector(mean + width)


def prepare_forecast_data(
    result,
    times: Tensor,
    *,
    channel=None,
    interval=None,
    interval_method="sample",
    trajectories=0,
    observed=None,
    history_times=None,
    history_values=None,
):
    """Plot one forecast origin, with optional marginal bands and joint draws.

    Gaussian intervals are explicit moment-based approximations. Sample
    intervals are marginal quantiles, not simultaneous trajectory bands.
    Observations are displayed only where finite; NaN denotes missing data.
    """
    mean, variance = result.mean, result.variance
    index = _channel(mean, channel)
    if variance.shape != mean.shape or not torch.isfinite(mean).all():
        raise ValueError("Forecast moments must be aligned and finite.")
    if not torch.isfinite(variance).all() or (variance < 0).any():
        raise ValueError("Forecast variance must be finite and nonnegative.")
    axis = _axis(len(mean), times)
    if interval_method not in ("sample", "gaussian"):
        raise ValueError("interval_method must be sample or gaussian.")
    if type(trajectories) is not int or not 0 <= trajectories <= 100:
        raise ValueError("trajectories must be an integer between 0 and 100.")
    samples = result.samples
    if trajectories or (interval is not None and interval_method == "sample"):
        if (
            samples is None
            or samples.ndim != 3
            or samples.shape[1:] != mean.shape
            or not len(samples)
            or not torch.isfinite(samples).all()
        ):
            raise ValueError("Aligned finite forecast trajectory samples are required.")
    lower = upper = label = None
    if interval is not None:
        if not 0 < interval < 1:
            raise ValueError("interval must be between zero and one.")
        if interval_method == "sample":
            tail = (1 - interval) / 2
            quantiles = result.quantiles(samples.new_tensor([tail, 1 - tail]))
            lower, upper = (_vector(row[:, index]) for row in quantiles)
        else:
            lower, upper = _interval(mean[:, index], variance[:, index], interval)
        label = f"{interval:g} marginal {interval_method} interval"
    series = []
    if trajectories:
        if trajectories > len(samples):
            raise ValueError("Requested more trajectories than supplied draws.")
        series.extend(
            PlotSeries(f"Trajectory {i}", axis, _vector(row[:, index]))
            for i, row in enumerate(samples[:trajectories])
        )
    series.append(
        PlotSeries(
            "Forecast mean",
            axis,
            _vector(mean[:, index]),
            lower=lower,
            upper=upper,
            interval_label=label,
        )
    )
    if observed is not None:
        if observed.shape != mean.shape or torch.isinf(observed).any():
            raise ValueError("Observed targets must align with forecast moments.")
        valid = torch.isfinite(observed[:, index])
        if valid.any():
            series.append(
                PlotSeries(
                    "Observed",
                    tuple(t for t, keep in zip(axis, valid.tolist(), strict=True) if keep),
                    _vector(observed[:, index][valid]),
                    kind="scatter",
                )
            )
    if (history_times is None) != (history_values is None):
        raise ValueError("Provide both history_times and history_values.")
    if history_times is not None:
        if history_values.ndim != 1 or not len(history_values):
            raise ValueError("History values must be a nonempty selected-channel vector.")
        history_axis = _axis(len(history_values), history_times)
        if history_axis[-1] >= axis[0]:
            raise ValueError("History must precede forecast times.")
        series.insert(0, PlotSeries("History", history_axis, _vector(history_values)))
    return PlotData(tuple(series), f"Forecast (channel {index})", "Time", "Value")


def plot_forecast(result=None, times=None, *, data=None, **kwargs):
    """Render a native ForecastResult without recomputing the forecast."""
    preparation = {}
    for key in (
        "channel",
        "interval",
        "interval_method",
        "trajectories",
        "observed",
        "history_times",
        "history_values",
    ):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if result is None or times is None:
            raise ValueError("Provide result and times, or prepared data.")
        data = prepare_forecast_data(result, times, **preparation)
    elif result is not None or times is not None or preparation:
        raise ValueError("Prepared data cannot be combined with forecast inputs.")
    return render_plot(data, **kwargs)


def prepare_classification_forecast_data(result, times: Tensor, *, class_names=None):
    """Plot marginal class probabilities for one origin and one task."""
    probabilities = result.probabilities
    if probabilities.ndim != 2 or not probabilities.numel() or result.task_axis:
        raise ValueError("Select one origin and task; expected horizon by class probabilities.")
    if not probabilities.is_floating_point() or not torch.isfinite(probabilities).all():
        raise ValueError("Expected finite floating-point probabilities.")
    tolerance = 100 * torch.finfo(probabilities.dtype).eps
    if (
        (probabilities < -tolerance).any()
        or (probabilities > 1 + tolerance).any()
        or ((probabilities.sum(-1) - 1).abs() > tolerance).any()
    ):
        raise ValueError("Class probabilities must lie on the simplex.")
    names = (
        tuple(f"Class {i}" for i in range(probabilities.shape[-1]))
        if class_names is None
        else tuple(class_names)
    )
    if len(names) != probabilities.shape[-1]:
        raise ValueError("Specify one name per class.")
    axis = _axis(len(probabilities), times)
    series = tuple(
        PlotSeries(name, axis, _vector(probabilities[:, i])) for i, name in enumerate(names)
    )
    return PlotData(series, "Classification forecast", "Time", "Probability")


def plot_classification_forecast(result=None, times=None, *, data=None, class_names=None, **kwargs):
    """Render native temporal class probabilities without resampling labels."""
    if data is None:
        if result is None or times is None:
            raise ValueError("Provide result and times, or prepared data.")
        data = prepare_classification_forecast_data(result, times, class_names=class_names)
    elif any(v is not None for v in (result, times, class_names)):
        raise ValueError("Prepared data cannot be combined with classification inputs.")
    return render_plot(data, **kwargs)


def prepare_forecast_metrics_data(metrics, *, metric="rmse", channel=None, horizons=None):
    """Plot native per-horizon forecast metrics, omitting missing target cells."""
    if metric not in ("rmse", "mae", "gaussian_nlpd", "coverage", "interval_width", "crps"):
        raise ValueError("Choose a per-horizon forecast metric.")
    values = getattr(metrics, metric)
    if values is None:
        raise ValueError("Requested metric is unavailable.")
    index = _channel(values, channel)
    if metrics.count.shape != values.shape:
        raise ValueError("Metric counts must align with values.")
    axis = _axis(len(values), horizons)
    valid = metrics.count[:, index] > 0
    if not valid.any():
        raise ValueError("No observed targets for the selected channel.")
    if not torch.isfinite(values[:, index][valid]).all():
        raise ValueError("Available metric values must be finite.")
    series = []
    start = 0
    while start < len(axis):
        if not valid[start]:
            start += 1
            continue
        end = start + 1
        while end < len(axis) and valid[end]:
            end += 1
        series.append(
            PlotSeries(
                metric if not series else f"{metric} (segment {len(series) + 1})",
                axis[start:end],
                _vector(values[start:end, index]),
                kind="scatter" if end - start == 1 else "line",
            )
        )
        start = end
    return PlotData(tuple(series), f"Forecast {metric}", "Horizon", metric)


def plot_forecast_metrics(metrics=None, *, data=None, **kwargs):
    """Render a per-horizon diagnostic from native ForecastMetrics."""
    preparation = {}
    for key in ("metric", "channel", "horizons"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if metrics is None:
            raise ValueError("Provide metrics or prepared data.")
        data = prepare_forecast_metrics_data(metrics, **preparation)
    elif metrics is not None or preparation:
        raise ValueError("Prepared data cannot be combined with metric inputs.")
    return render_plot(data, **kwargs)


def prepare_decomposition_data(result, times: Tensor, *, component_names=None, interval=None):
    """Display additive latent means and optional marginal Gaussian intervals.

    Total uncertainty uses the native total covariance, retaining cross
    terms between conditioned components.
    """
    mean = result.mean
    if mean.ndim != 2 or not mean.numel() or result.baseline.shape != (mean.shape[-1],):
        raise ValueError("Expected unbatched additive component moments.")
    axis = _axis(mean.shape[-1], times)
    names = (
        tuple(f"Component {i}" for i in range(len(mean)))
        if component_names is None
        else tuple(component_names)
    )
    if len(names) != len(mean):
        raise ValueError("Specify one name per component.")
    series = [PlotSeries("Baseline", axis, _vector(result.baseline))]
    moments = list(zip(names, mean, result.variance, strict=True))
    moments.append(("Total", result.total_mean, result.total_covariance.diagonal()))
    for name, center, variance in moments:
        lower = upper = label = None
        if interval is not None:
            lower, upper = _interval(center, variance, interval)
            label = f"{interval:g} marginal Gaussian interval"
        series.append(
            PlotSeries(name, axis, _vector(center), lower=lower, upper=upper, interval_label=label)
        )
    return PlotData(tuple(series), "Additive latent decomposition", "Time", "Value")


def plot_decomposition(result=None, times=None, *, model=None, X=None, data=None, **kwargs):
    """Render native additive components or compute them from a fitted model."""
    preparation = {}
    for key in ("component_names", "interval"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    outcome_space = kwargs.pop("outcome_space", None)
    if data is None:
        if times is None:
            raise ValueError("Provide explicit times.")
        if model is not None:
            if result is not None or X is None:
                raise ValueError("Provide either result or model and X.")
            _inputs(X, 0)
            with torch.no_grad():
                result = additive_component_posterior(
                    model, X, outcome_space="original" if outcome_space is None else outcome_space
                )
        elif result is None or X is not None or outcome_space is not None:
            raise ValueError("Provide either result or model and X.")
        data = prepare_decomposition_data(result, times, **preparation)
    elif any(v is not None for v in (result, times, model, X, outcome_space)) or preparation:
        raise ValueError("Prepared data cannot be combined with decomposition inputs.")
    return render_plot(data, **kwargs)
