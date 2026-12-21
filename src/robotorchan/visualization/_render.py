"""Render prepared line, scatter and interval data with optional backends."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from robotorchan.visualization._data import PlotData


@dataclass(frozen=True, slots=True)
class PlotStyle:
    """Shared display options; None leaves a setting to the backend."""

    figsize: tuple[float, float] | None = None
    font_size: float | None = None
    font_family: str | None = None
    grid: bool | None = None
    legend: bool | None = None
    line_width: float | None = None
    marker_size: float | None = None
    interval_alpha: float = 0.2
    title: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    xscale: str | None = None
    yscale: str | None = None


def _resolve_style(style: PlotStyle | Mapping[str, Any] | None, **style_overrides) -> PlotStyle:
    """Normalize reusable style without modifying the caller's settings."""
    if style is None:
        style = PlotStyle()
    elif isinstance(style, Mapping):
        style = PlotStyle(**style)
    elif not isinstance(style, PlotStyle):
        raise TypeError("style must be a PlotStyle, mapping, or None.")
    return replace(style, **style_overrides)


def render_plot(
    data: PlotData,
    *,
    backend: str = "matplotlib",
    style: PlotStyle | Mapping[str, Any] | None = None,
    ax=None,
    fig=None,
    series_kwargs: Mapping[str, Mapping] | None = None,
    interval_kwargs: Mapping[str, Mapping] | None = None,
    backend_kwargs: Mapping | None = None,
    **style_overrides,
):
    """Render prepared data; return native Axes or Figure without showing it.

    Pass a PlotStyle or a mapping of its fields as style.
    Per-call style fields override reusable style. Series and interval mappings
    are keyed by series name and contain native artist or trace options.
    backend_kwargs contains Matplotlib rcParams or Plotly layout options.
    """
    settings = _resolve_style(style, **style_overrides)
    if not 0 <= settings.interval_alpha <= 1:
        raise ValueError("interval_alpha must lie between zero and one.")
    if any(scale not in (None, "linear", "log") for scale in (settings.xscale, settings.yscale)):
        raise ValueError("Only linear and log scales are supported.")
    names = {item.name for item in data.series}
    series_kwargs = series_kwargs or {}
    interval_kwargs = interval_kwargs or {}
    if set(series_kwargs) - names:
        raise ValueError("Unknown series styling key.")
    if set(interval_kwargs) - {item.name for item in data.series if item.lower is not None}:
        raise ValueError("Unknown interval styling key.")
    if backend == "matplotlib":
        if fig is not None:
            raise ValueError("Matplotlib accepts ax, not fig.")
        from robotorchan.visualization._matplotlib import render

        return render(data, settings, ax, series_kwargs, interval_kwargs, backend_kwargs or {})
    if backend == "plotly":
        if ax is not None:
            raise ValueError("Plotly accepts fig, not ax.")
        from robotorchan.visualization._plotly import render

        return render(data, settings, fig, series_kwargs, interval_kwargs, backend_kwargs or {})
    raise ValueError("backend must be 'matplotlib' or 'plotly'.")
