"""Physical profiles, decoded posterior displays and partial measurements."""

import math
from statistics import NormalDist

import torch

from robotorchan.functional.data import FunctionalData
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._render import render_plot


def _axes(data, channel):
    if channel is None:
        if data.values.size(2) != 1:
            raise ValueError("Select a channel for multichannel data.")
        channel = 0
    if type(channel) is not int or not 0 <= channel < data.values.size(2):
        raise ValueError("Invalid channel.")
    label = data.channels[channel] if data.channels else f"Channel {channel}"
    x = data.domain + (f" [{data.grid_unit}]" if data.grid_unit else "")
    y = label + (f" [{data.units[channel]}]" if data.units else "")
    return channel, x, y


def _values(tensor):
    return tensor.detach().cpu().tolist()


def prepare_functional_curves_data(
    data: FunctionalData,
    *,
    channel=None,
    labels=None,
    profiles=None,
    mean=None,
    variance=None,
    interval=0.95,
    samples=None,
    target=None,
    tolerance=None,
    title="Functional response",
):
    """Overlay masked observations and aligned curves on a physical grid.

    Each named profile, mean, variance and target is a vector [m] in the
    selected channel's units. Pass joint draws [draw,m] from the same posterior.
    Masked observations are omitted without joining across gaps.
    """
    c, xlabel, ylabel = _axes(data, channel)
    x = _values(data.grid)
    if labels is None:
        labels = [f"Observed {i}" for i in range(len(data.values))]
    if len(labels) != len(data.values):
        raise ValueError("Expected one label per observation.")
    series = []
    for name, y, mask in zip(labels, data.values[:, :, c], data.mask[:, :, c], strict=True):
        if mask.any():
            series.append(PlotSeries(name, _values(data.grid[mask]), _values(y[mask]), "scatter"))

    def vector(y):
        if y.shape != data.grid.shape or not torch.isfinite(y).all():
            raise ValueError("Expected finite vectors aligned to the grid.")
        return y.detach().cpu()

    for name, y in (profiles or {}).items():
        series.append(PlotSeries(name, x, vector(y).tolist()))
    if variance is not None and mean is None:
        raise ValueError("A variance requires a mean.")
    if mean is not None:
        mu = vector(mean)
        bounds = {}
        if variance is not None:
            var = vector(variance)
            if (var < 0).any() or not 0 < interval < 1:
                raise ValueError("Invalid variance or interval.")
            width = NormalDist().inv_cdf((1 + interval) / 2) * var.sqrt()
            bounds = dict(
                lower=(mu - width).tolist(),
                upper=(mu + width).tolist(),
                interval_label=f"{interval:.1%} pointwise Gaussian interval",
            )
        series.append(PlotSeries("Posterior mean", x, mu.tolist(), **bounds))
    if samples is not None:
        if samples.ndim != 2 or not len(samples):
            raise ValueError("Expected joint draws [draw,m].")
        for i, y in enumerate(samples):
            series.append(PlotSeries(f"Joint draw {i + 1}", x, vector(y).tolist()))
    if tolerance is not None and target is None:
        raise ValueError("Tolerance requires a target.")
    if target is not None:
        y = vector(target)
        bounds = {}
        if tolerance is not None:
            if not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError("Expected a finite nonnegative tolerance.")
            bounds = dict(
                lower=(y - tolerance).tolist(),
                upper=(y + tolerance).tolist(),
                interval_label="Target tolerance",
            )
        series.append(PlotSeries("Target", x, y.tolist(), **bounds))
    return PlotData(series, title, xlabel, ylabel)


def prepare_functional_map_data(
    data: FunctionalData,
    sd,
    *,
    channel=None,
    settings=None,
    setting_label="Experiment",
    title="Posterior standard deviation",
):
    """Overlay measured coordinates on [experiment,m] posterior standard deviations."""
    c, xlabel, zlabel = _axes(data, channel)
    if sd.shape != data.values.shape[:2] or (sd < 0).any():
        raise ValueError("Expected nonnegative standard deviations [experiment,m].")
    if settings is None:
        settings = torch.arange(len(sd), device=data.grid.device)
    if settings.shape != (len(sd),):
        raise ValueError("Expected one increasing setting per experiment.")
    i, j = data.mask[:, :, c].nonzero(as_tuple=True)
    points = ()
    if len(i):
        points = (
            PlotSeries(
                "Measured", _values(data.grid[j]), _values(settings.to(i.device)[i]), "scatter"
            ),
        )
    return FieldPlotData(
        _values(data.grid),
        _values(settings),
        _values(sd),
        title,
        xlabel,
        setting_label,
        zlabel,
        points,
    )


def plot_functional_curves(data, *, backend="matplotlib", render_options=None, **kwargs):
    """Render a physical response with optional native backend settings."""
    return render_plot(
        prepare_functional_curves_data(data, **kwargs), backend=backend, **(render_options or {})
    )


def plot_functional_map(data, sd, *, backend="matplotlib", render_options=None, **kwargs):
    """Render partial observations and posterior uncertainty."""
    return render_field(
        prepare_functional_map_data(data, sd, **kwargs), backend=backend, **(render_options or {})
    )
