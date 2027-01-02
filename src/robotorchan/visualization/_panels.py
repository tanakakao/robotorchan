"""Private helpers for arranging selected model outputs in native figures."""

from collections.abc import Sequence
from math import isfinite

from robotorchan.visualization._render import _resolve_style


def _selection(model, output_index, output_names, layout, columns):
    if layout not in ("subplots", "overlay"):
        raise ValueError("layout must be 'subplots' or 'overlay'.")
    if type(columns) is not int or columns < 1:
        raise ValueError("columns must be a positive integer.")
    multiple = isinstance(output_index, (str, Sequence))
    if not multiple and output_names is None:
        return None
    if model is None:
        raise ValueError("Output selection requires a model.")
    if output_index is None and model.num_outputs != 1:
        raise ValueError("Specify output_index for multi-output predictions.")
    if isinstance(output_index, str):
        if output_index != "all":
            raise ValueError("output_index must be an integer, sequence or 'all'.")
        indices = tuple(range(model.num_outputs))
    elif multiple:
        indices = tuple(output_index)
    else:
        indices = (0 if output_index is None else output_index,)
    if (
        not indices
        or any(type(i) is not int or not 0 <= i < model.num_outputs for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Specify distinct valid output indices.")
    if output_names is None:
        names = tuple(f"Output {i}" for i in indices)
    else:
        if isinstance(output_names, str):
            raise ValueError("output_names must be a sequence of labels.")
        names = tuple(output_names)
        if (
            len(names) != len(indices)
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Provide one distinct output name per selected output.")
    return tuple(zip(indices, names, strict=True))


def _panel_figure(panels, draw, columns, options, *, surface=False):
    """Draw each panel using existing single-panel renderers."""
    options = dict(options)
    backend = options.pop("backend", "matplotlib")
    if options.pop("ax", None) is not None or options.pop("fig", None) is not None:
        raise ValueError("Subplots create their own figure.")
    columns = min(columns, len(panels))
    rows = (len(panels) + columns - 1) // columns
    style = _resolve_style(options.get("style"))
    figsize = options.pop("figsize", style.figsize)
    if figsize is None:
        figsize = (5 * columns, 3 * rows)
    if len(figsize) != 2 or any(not isfinite(v) or v <= 0 for v in figsize):
        raise ValueError("figsize must contain two positive finite values.")
    options["style"] = _resolve_style(style, figsize=None)
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            rows,
            columns,
            squeeze=False,
            figsize=figsize,
            subplot_kw={"projection": "3d"} if surface else {},
        )
        try:
            for panel, ax in zip(panels, axes.flat, strict=False):
                draw(panel, {**options, "backend": backend, "ax": ax})
            for ax in list(axes.flat)[len(panels) :]:
                ax.set_visible(False)
            fig.tight_layout()
        except Exception:
            plt.close(fig)
            raise
        return fig, axes
    if backend != "plotly":
        raise ValueError("Unknown backend.")
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=[" " for _ in panels],
        specs=[
            [{"type": "scene" if surface else "xy"} for _ in range(columns)] for _ in range(rows)
        ],
    )
    seen = set()
    for index, panel in enumerate(panels):
        rendered = draw(panel, {**options, "backend": backend})
        row, col = index // columns + 1, index % columns + 1
        fig.layout.annotations[index].text = rendered.layout.title.text
        if index == 0:
            settings = rendered.layout.to_plotly_json()
            for key in ("title", "xaxis", "yaxis", "scene", "annotations", "width", "height"):
                settings.pop(key, None)
            fig.update_layout(**settings)
        for trace in rendered.data:
            # One shared legend entry for identical series across panels.
            key = (trace.name, trace.legendgroup) if hasattr(trace, "legendgroup") else None
            if key is not None:
                if key in seen:
                    trace.showlegend = False
                elif trace.showlegend is not False:
                    seen.add(key)
            fig.add_trace(trace, row=row, col=col)
            added = fig.data[-1]
            if getattr(added, "showscale", False):
                domain = fig.get_subplot(row, col)
                x, y = (
                    (domain.domain.x, domain.domain.y)
                    if surface
                    else (domain.xaxis.domain, domain.yaxis.domain)
                )
                added.colorbar.update(x=x[1], y=sum(y) / 2, len=y[1] - y[0], thickness=12)
        if surface:
            scene = rendered.layout.scene.to_plotly_json()
            fig.update_scenes(scene, row=row, col=col)
        else:
            fig.update_xaxes(rendered.layout.xaxis.to_plotly_json(), row=row, col=col)
            fig.update_yaxes(rendered.layout.yaxis.to_plotly_json(), row=row, col=col)
    fig.update_layout(width=round(figsize[0] * 96), height=round(figsize[1] * 96))
    return fig
