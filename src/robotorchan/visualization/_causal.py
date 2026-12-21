"""Causal visualization of declared DAGs and actual intervention samples."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._history import _axis
from robotorchan.visualization._render import PlotStyle, _resolve_style, render_plot


def prepare_causal_graph_data(graph):
    """Return a deterministic layered layout and directed edges in graph order.

    The graph is supplied by the caller; this function does not discover
    edges or infer causal relationships from observations.
    """
    levels = {}
    for node in graph.topological_order:
        parents = graph.parents_of(node)
        levels[node] = max((levels[parent] + 1 for parent in parents), default=0)
    positions = {}
    for level in range(max(levels.values()) + 1):
        nodes = [node for node in graph.nodes if levels[node] == level]
        for index, node in enumerate(nodes):
            positions[node] = (float(level), float((len(nodes) - 1) / 2 - index))
    return {"positions": positions, "edges": tuple(graph.to_edges())}


def plot_causal_graph(
    graph=None,
    *,
    data=None,
    backend="matplotlib",
    ax=None,
    fig=None,
    style: PlotStyle | Mapping[str, Any] | None = None,
    node_kwargs=None,
    edge_kwargs=None,
    backend_kwargs=None,
    **style_overrides,
):
    """Draw a declared DAG with directed arrows and native styling options.

    Returns Matplotlib Axes or Plotly Figure. No NetworkX dependency is
    needed. Graph layout is intentionally simple and deterministic.
    Pass a PlotStyle or mapping as style; per-call style fields override it.
    """
    if data is None:
        if graph is None:
            raise ValueError("Provide graph or prepared data.")
        data = prepare_causal_graph_data(graph)
    elif graph is not None:
        raise ValueError("Prepared data cannot be combined with a graph.")
    settings = _resolve_style(style, **style_overrides)
    positions = data["positions"]
    edges = data["edges"]
    names = tuple(positions)
    if not names:
        raise ValueError("Expected a nonempty graph.")
    x, y = zip(*(positions[node] for node in names), strict=True)
    nodes = dict(node_kwargs or {})
    arrows = dict(edge_kwargs or {})
    options = dict(backend_kwargs or {})
    title = "Declared causal graph" if settings.title is None else settings.title
    if backend == "matplotlib":
        if fig is not None:
            raise ValueError("Matplotlib accepts ax, not fig.")
        try:
            import matplotlib as mpl
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError("Install robotorchan[visualization] for Matplotlib.") from exc
        if settings.font_family is not None:
            options["font.family"] = settings.font_family
        if settings.font_size is not None:
            options["font.size"] = settings.font_size
        with mpl.rc_context(options):
            if ax is None:
                _, ax = plt.subplots(figsize=settings.figsize)
            elif settings.figsize is not None:
                ax.figure.set_size_inches(*settings.figsize)
            arrows.setdefault("arrowstyle", "->")
            arrows.setdefault("shrinkA", 12)
            arrows.setdefault("shrinkB", 12)
            if settings.line_width is not None:
                arrows.setdefault("linewidth", settings.line_width)
            for source, target in edges:
                ax.annotate(
                    "", xy=positions[target], xytext=positions[source], arrowprops=dict(arrows)
                )
            nodes.setdefault("s", 100 if settings.marker_size is None else settings.marker_size**2)
            ax.scatter(x, y, **nodes)
            for node, (nx, ny) in positions.items():
                ax.annotate(node, (nx, ny), xytext=(0, 10), textcoords="offset points", ha="center")
            ax.margins(0.25)
            ax.set(title=title)
            ax.set_axis_off()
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
    arrows.setdefault("arrowhead", 2)
    arrows.setdefault("arrowsize", 1)
    arrows.setdefault("standoff", 8)
    arrows.setdefault("startstandoff", 8)
    if settings.line_width is not None:
        arrows.setdefault("arrowwidth", settings.line_width)
    for source, target in edges:
        sx, sy = positions[source]
        tx, ty = positions[target]
        fig.add_annotation(
            x=tx,
            y=ty,
            ax=sx,
            ay=sy,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            **arrows,
        )
    nodes.setdefault("mode", "markers+text")
    nodes.setdefault("textposition", "top center")
    if settings.marker_size is not None:
        nodes.setdefault("marker_size", settings.marker_size)
    fig.add_trace(go.Scatter(x=x, y=y, text=names, **nodes))
    fig.update_layout(**options)
    fig.update_layout(title_text=title, showlegend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    if settings.figsize is not None:
        fig.update_layout(
            width=round(settings.figsize[0] * 96), height=round(settings.figsize[1] * 96)
        )
    if settings.font_size is not None:
        fig.update_layout(font_size=settings.font_size)
    if settings.font_family is not None:
        fig.update_layout(font_family=settings.font_family)
    return fig


def prepare_intervention_effect_data(
    values,
    samples: Tensor,
    *,
    intervention_name="Intervention",
    outcome_name="Outcome",
    interval=None,
):
    """Summarize sampled interventional outcomes, not observational conditioning.

    Samples have shape draws by intervention levels; intervals are empirical
    marginal quantiles. No causal discovery or independent resampling occurs.
    """
    if samples.ndim != 2 or not samples.numel() or not samples.is_floating_point():
        raise ValueError("Expected floating samples of shape draws by intervention levels.")
    if not torch.isfinite(samples).all():
        raise ValueError("Intervention samples must be finite.")
    axis = _axis(samples.shape[1], values)
    lower = upper = label = None
    if interval is not None:
        if not 0 < interval < 1:
            raise ValueError("interval must be between zero and one.")
        tail = (1 - interval) / 2
        bounds = torch.quantile(samples, samples.new_tensor([tail, 1 - tail]), dim=0)
        lower, upper = (_vector(row) for row in bounds)
        label = f"{interval:g} marginal sample interval"
    return PlotData(
        (
            PlotSeries(
                "Interventional mean",
                axis,
                _vector(samples.mean(0)),
                lower=lower,
                upper=upper,
                interval_label=label,
            ),
        ),
        "Interventional response",
        intervention_name,
        outcome_name,
    )


def plot_intervention_effect(values=None, samples=None, *, data=None, **kwargs):
    """Render a supplied do-intervention sample distribution over explicit levels."""
    preparation = {}
    for key in ("intervention_name", "outcome_name", "interval"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if values is None or samples is None:
            raise ValueError("Provide intervention levels and samples, or prepared data.")
        data = prepare_intervention_effect_data(values, samples, **preparation)
    elif values is not None or samples is not None or preparation:
        raise ValueError("Prepared data cannot be combined with intervention inputs.")
    return render_plot(data, **kwargs)
