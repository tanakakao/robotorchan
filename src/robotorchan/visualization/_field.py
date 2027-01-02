"""Reusable two-dimensional scalar fields and native rendering."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from itertools import pairwise
from math import isfinite, log10
from typing import Any

from robotorchan.visualization._data import PlotSeries
from robotorchan.visualization._render import PlotStyle, _resolve_style


@dataclass(frozen=True, slots=True)
class FieldPlotData:
    """Scalar values on a rectangular grid, indexed as z[y][x]."""

    x: tuple[float, ...]
    y: tuple[float, ...]
    z: tuple[tuple[float, ...], ...]
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    zlabel: str = ""
    points: tuple[PlotSeries, ...] = ()

    def __post_init__(self):
        for name in ("x", "y"):
            values = tuple(float(v) for v in getattr(self, name))
            if not values or not all(isfinite(v) for v in values):
                raise ValueError("Grid coordinates must be finite and nonempty.")
            if any(a >= b for a, b in pairwise(values)):
                raise ValueError("Grid coordinates must be strictly increasing.")
            object.__setattr__(self, name, values)
        z = tuple(tuple(float(v) for v in row) for row in self.z)
        if len(z) != len(self.y) or any(len(row) != len(self.x) for row in z):
            raise ValueError("Field shape must be len(y) by len(x).")
        if not all(isfinite(v) for row in z for v in row):
            raise ValueError("Field values must be finite.")
        object.__setattr__(self, "z", z)

    def to_dict(self):
        """Return JSON-compatible coordinates and values."""
        data = asdict(self)
        for item in data["points"]:
            for key in ("x_error", "y_error"):
                if item[key] is None:
                    del item[key]
        return data


def render_field(
    data: FieldPlotData,
    *,
    backend="matplotlib",
    kind="heatmap",
    style: PlotStyle | Mapping[str, Any] | None = None,
    ax=None,
    fig=None,
    field_kwargs=None,
    point_kwargs=None,
    backend_kwargs=None,
    colorbar=True,
    **style_overrides,
):
    """Draw a heatmap, filled contour or 3D surface from prepared data.

    Pass a PlotStyle or mapping as style; per-call style fields override it.
    """
    settings = _resolve_style(style, **style_overrides)
    if kind not in ("heatmap", "contour", "surface"):
        raise ValueError("Unknown field kind.")
    if kind != "heatmap" and min(len(data.x), len(data.y)) < 2:
        raise ValueError("Contours and surfaces need at least two points per axis.")
    if settings.xscale not in (None, "linear", "log") or settings.yscale not in (
        None,
        "linear",
        "log",
    ):
        raise ValueError("Only linear and log scales are supported.")

    def surface_heights(point):
        import numpy as np

        # Interpolate the displayed field, not an off-slice model prediction.
        return [
            float(np.interp(y, data.y, [np.interp(x, data.x, row) for row in data.z]))
            for x, y in zip(point.x, point.y, strict=True)
        ]

    if kind == "surface":
        for point in data.points:
            if any(
                not data.x[0] <= x <= data.x[-1] or not data.y[0] <= y <= data.y[-1]
                for x, y in zip(point.x, point.y, strict=True)
            ):
                raise ValueError("Surface overlay points must lie inside the displayed grid.")
    options = dict(field_kwargs or {})
    backend_options = dict(backend_kwargs or {})
    title = data.title if settings.title is None else settings.title
    xlabel = data.xlabel if settings.xlabel is None else settings.xlabel
    ylabel = data.ylabel if settings.ylabel is None else settings.ylabel
    if backend == "matplotlib":
        if fig is not None:
            raise ValueError("Matplotlib accepts ax, not fig.")
        try:
            import matplotlib as mpl
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError as exc:
            raise ImportError("Install robotorchan[visualization] for Matplotlib.") from exc
        if settings.font_family is not None:
            backend_options["font.family"] = settings.font_family
        if settings.font_size is not None:
            backend_options["font.size"] = settings.font_size
        with mpl.rc_context(backend_options):
            if ax is None:
                _, ax = plt.subplots(
                    figsize=settings.figsize,
                    subplot_kw={"projection": "3d"} if kind == "surface" else {},
                )
            elif settings.figsize is not None:
                ax.figure.set_size_inches(*settings.figsize)
            if (getattr(ax, "name", "") == "3d") != (kind == "surface"):
                raise ValueError("Axes projection must match the field kind.")
            if kind == "heatmap":
                options.setdefault("shading", "auto")
                artist = ax.pcolormesh(data.x, data.y, data.z, **options)
            elif kind == "contour":
                artist = ax.contourf(data.x, data.y, data.z, **options)
            else:
                xx, yy = np.meshgrid(data.x, data.y)
                artist = ax.plot_surface(xx, yy, np.asarray(data.z), **options)
                ax.set_zlabel(data.zlabel)
            for point in data.points:
                marker = {"label": point.name, "marker": "o"}
                marker.update((point_kwargs or {}).get(point.name, {}))
                if kind == "surface":
                    ax.scatter(point.x, point.y, surface_heights(point), **marker)
                else:
                    ax.scatter(point.x, point.y, **marker)
            if data.points and settings.legend is not False:
                ax.legend()
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            if colorbar:
                ax.figure.colorbar(artist, ax=ax, label=data.zlabel)
            for axis in ("x", "y"):
                scale = getattr(settings, f"{axis}scale")
                limits = getattr(settings, f"{axis}lim")
                if scale is not None:
                    getattr(ax, f"set_{axis}scale")(scale)
                if limits is not None:
                    getattr(ax, f"set_{axis}lim")(limits)
            if settings.grid is not None:
                ax.grid(settings.grid)
        return ax
    if backend != "plotly":
        raise ValueError("backend must be 'matplotlib' or 'plotly'.")
    if ax is not None:
        raise ValueError("Plotly accepts fig, not ax.")
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError("Install robotorchan[visualization-plotly] for Plotly.") from exc
    if fig is None:
        fig = go.Figure()
    constructor = {"heatmap": go.Heatmap, "contour": go.Contour, "surface": go.Surface}[kind]
    options.setdefault("showscale", colorbar)
    options.setdefault("colorbar", {"title": data.zlabel})
    fig.add_trace(constructor(x=data.x, y=data.y, z=data.z, **options))
    for point in data.points:
        marker = {"name": point.name, "mode": "markers"}
        marker.update((point_kwargs or {}).get(point.name, {}))
        if kind == "surface":
            fig.add_trace(go.Scatter3d(x=point.x, y=point.y, z=surface_heights(point), **marker))
        else:
            fig.add_trace(go.Scatter(x=point.x, y=point.y, **marker))
    if settings.legend is not None:
        fig.update_layout(showlegend=settings.legend)
    fig.update_layout(**backend_options)
    fig.update_layout(title_text=title)
    if settings.figsize is not None:
        fig.update_layout(
            width=round(settings.figsize[0] * 96), height=round(settings.figsize[1] * 96)
        )
    if settings.font_size is not None:
        fig.update_layout(font_size=settings.font_size)
    if settings.font_family is not None:
        fig.update_layout(font_family=settings.font_family)
    for axis, label in (("x", xlabel), ("y", ylabel)):
        update = {"title": label}
        scale = getattr(settings, f"{axis}scale")
        limits = getattr(settings, f"{axis}lim")
        if scale is not None:
            update["type"] = scale
        if limits is not None:
            update["range"] = [log10(v) for v in limits] if scale == "log" else limits
        if settings.grid is not None:
            update["showgrid"] = settings.grid
        if kind == "surface":
            fig.update_layout(scene={f"{axis}axis": update})
        else:
            getattr(fig, f"update_{axis}axes")(**update)
    if kind == "surface":
        fig.update_layout(scene_zaxis_title=data.zlabel)
    return fig
