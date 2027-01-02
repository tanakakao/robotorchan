"""Matplotlib rendering without global style or figure lifecycle changes."""

from __future__ import annotations


def render(data, style, ax, series_kwargs, interval_kwargs, backend_kwargs):
    """Render on caller-owned axes or create a new figure."""
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install robotorchan[visualization] for Matplotlib.") from exc

    rc = dict(backend_kwargs)
    if style.font_size is not None:
        rc["font.size"] = style.font_size
    if style.font_family is not None:
        rc["font.family"] = style.font_family
    with mpl.rc_context(rc):
        if ax is None:
            _, ax = plt.subplots(figsize=style.figsize)
        elif style.figsize is not None:
            ax.figure.set_size_inches(*style.figsize)
        for item in data.series:
            options = dict(series_kwargs.get(item.name, {}))
            options.setdefault("label", item.name)
            if item.kind == "line":
                if style.line_width is not None and "lw" not in options:
                    options.setdefault("linewidth", style.line_width)
                (artist,) = ax.plot(item.x, item.y, **options)
                color = artist.get_color()
            else:
                if style.marker_size is not None:
                    options.setdefault("s", style.marker_size**2)
                artist = ax.scatter(item.x, item.y, **options)
                if item.x_error is not None or item.y_error is not None:
                    error_color = artist.get_facecolor()
                    if not len(error_color):
                        error_color = artist.get_edgecolor()
                    ax.errorbar(
                        item.x,
                        item.y,
                        xerr=item.x_error,
                        yerr=item.y_error,
                        fmt="none",
                        ecolor=error_color[0] if len(error_color) else "gray",
                        capsize=3,
                        alpha=0.7,
                        label="_nolegend_",
                    )
                color = None
            if item.lower is not None:
                band = dict(interval_kwargs.get(item.name, {}))
                band.setdefault("alpha", style.interval_alpha)
                if not {"color", "facecolor", "facecolors", "fc"}.intersection(band):
                    band["color"] = color
                if item.interval_label is not None:
                    band.setdefault("label", item.interval_label)
                ax.fill_between(item.x, item.lower, item.upper, **band)
        text_options = {}
        if style.font_size is not None:
            text_options["fontsize"] = style.font_size
        if style.font_family is not None:
            text_options["fontfamily"] = style.font_family
        ax.set_title(data.title if style.title is None else style.title, **text_options)
        ax.set_xlabel(data.xlabel if style.xlabel is None else style.xlabel, **text_options)
        ax.set_ylabel(data.ylabel if style.ylabel is None else style.ylabel, **text_options)
        for axis in ("x", "y"):
            scale = getattr(style, f"{axis}scale")
            limits = getattr(style, f"{axis}lim")
            if scale is not None:
                getattr(ax, f"set_{axis}scale")(scale)
            if limits is not None:
                getattr(ax, f"set_{axis}lim")(limits)
        if style.grid is not None:
            ax.grid(style.grid)
        if style.legend is not False:
            ax.legend()
        elif ax.get_legend() is not None:
            ax.get_legend().remove()
        if style.font_size is not None:
            ax.tick_params(labelsize=style.font_size)
        if style.font_family is not None:
            for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
                label.set_fontfamily(style.font_family)
    return ax
