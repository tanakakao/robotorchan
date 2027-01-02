"""Plotly rendering with native trace and layout options."""

from __future__ import annotations

from math import log10


def render(data, style, fig, series_kwargs, interval_kwargs, backend_kwargs):
    """Render a new or caller-owned Plotly Figure."""
    try:
        import plotly.graph_objects as go
        from plotly.colors import qualitative
    except ImportError as exc:
        raise ImportError("Install robotorchan[visualization-plotly] for Plotly.") from exc

    if fig is None:
        fig = go.Figure()
    for index, item in enumerate(data.series):
        color = qualitative.Plotly[index % len(qualitative.Plotly)]
        options = dict(series_kwargs.get(item.name, {}))
        options.setdefault("name", item.name)
        options.setdefault("legendgroup", item.name)
        options.setdefault("mode", "lines" if item.kind == "line" else "markers")
        if item.kind == "line":
            line = dict(options.get("line", {}))
            if "line_color" not in options:
                line.setdefault("color", color)
            if style.line_width is not None and "line_width" not in options:
                line.setdefault("width", style.line_width)
            options["line"] = line
            color = options.get("line_color", line.get("color", color))
        else:
            marker = dict(options.get("marker", {}))
            if "marker_color" not in options:
                marker.setdefault("color", color)
            if style.marker_size is not None and "marker_size" not in options:
                marker.setdefault("size", style.marker_size)
            options["marker"] = marker
            for axis, error in (("x", item.x_error), ("y", item.y_error)):
                if error is not None:
                    options.setdefault(f"error_{axis}", {"type": "data", "array": error})
        if item.lower is not None:
            band = dict(interval_kwargs.get(item.name, {}))
            band.setdefault("fillcolor", color)
            band.setdefault("opacity", style.interval_alpha)
            band.setdefault("name", item.interval_label or item.name)
            band.setdefault("showlegend", item.interval_label is not None)
            band.setdefault("legendgroup", item.name)
            band.setdefault("hoverinfo", "skip")
            band.setdefault("line", {"width": 0})
            band.setdefault("mode", "lines")
            fig.add_trace(
                go.Scatter(
                    x=(*item.x, *reversed(item.x)),
                    y=(*item.upper, *reversed(item.lower)),
                    fill="toself",
                    **band,
                )
            )
        fig.add_trace(go.Scatter(x=item.x, y=item.y, **options))
    fig.update_layout(**backend_kwargs)
    fig.update_layout(
        title_text=data.title if style.title is None else style.title,
        xaxis_title=data.xlabel if style.xlabel is None else style.xlabel,
        yaxis_title=data.ylabel if style.ylabel is None else style.ylabel,
    )
    if style.figsize is not None:
        fig.update_layout(width=round(style.figsize[0] * 96), height=round(style.figsize[1] * 96))
    if style.font_size is not None:
        fig.update_layout(font_size=style.font_size)
    if style.font_family is not None:
        fig.update_layout(font_family=style.font_family)
    if style.legend is not None:
        fig.update_layout(showlegend=style.legend)
    for axis in ("x", "y"):
        update = {}
        scale = getattr(style, f"{axis}scale")
        limits = getattr(style, f"{axis}lim")
        if scale is not None:
            update["type"] = scale
        if limits is not None:
            actual_scale = scale or getattr(fig.layout, f"{axis}axis").type
            update["range"] = [log10(v) for v in limits] if actual_scale == "log" else limits
        if style.grid is not None:
            update["showgrid"] = style.grid
        getattr(fig, f"update_{axis}axes")(**update)
    return fig
