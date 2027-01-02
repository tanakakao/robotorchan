"""BoTorch-native posterior and kernel visualization preparation."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from math import isfinite, prod
from statistics import NormalDist

import torch
from botorch.models import ModelListGP
from botorch.posteriors.gpytorch import GPyTorchPosterior
from torch import Tensor

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._panels import _panel_figure, _selection
from robotorchan.visualization._render import render_plot
from robotorchan.visualization._study import map_axes, objective_scale, resolve_slice, study_axes


def _vector(values: Tensor) -> tuple[float, ...]:
    return tuple(values.detach().cpu().tolist())


def _inputs(X: Tensor, dimension: int) -> Tensor:
    if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
        raise ValueError("X must be a nonempty n by d tensor.")
    if not X.is_floating_point() or not torch.isfinite(X).all():
        raise ValueError("X must contain finite floating-point coordinates.")
    if not 0 <= dimension < X.shape[-1]:
        raise ValueError("Invalid input dimension.")
    return X


def _output(values: Tensor, n: int, output_index: int | None) -> Tensor:
    if values.ndim != 2 or values.shape[0] != n:
        raise ValueError("Expected an unbatched posterior with shape n by m.")
    if output_index is None:
        if values.shape[1] != 1:
            raise ValueError("Specify output_index for multi-output predictions.")
        output_index = 0
    if not 0 <= output_index < values.shape[1]:
        raise ValueError("Invalid output_index.")
    return values[:, output_index]


def _posterior(model, X, observation_noise):
    if getattr(model, "training", False):
        raise ValueError("Call model.eval() before visualization.")
    return model.posterior(X, observation_noise=observation_noise)


def _ordered(X, dimension):
    X = _inputs(X, dimension)
    order = X[:, dimension].argsort()
    X = X[order]
    if (X[1:, dimension] <= X[:-1, dimension]).any():
        raise ValueError("Plot coordinates must be distinct.")
    other = [i for i in range(X.shape[1]) if i != dimension]
    if other and not torch.equal(X[:, other], X[:1, other].expand_as(X[:, other])):
        raise ValueError("All other input dimensions must be fixed for a slice.")
    return X


def _training_model(model, output_index):
    """Resolve the child and local output index of a native ModelListGP."""
    if not isinstance(model, ModelListGP):
        return model, output_index
    if output_index is None:
        if model.num_outputs != 1:
            raise ValueError("Specify output_index for multi-output predictions.")
        output_index = 0
    if not 0 <= output_index < model.num_outputs:
        raise ValueError("Invalid output_index.")
    for child in model.models:
        if output_index < child.num_outputs:
            return child, output_index
        output_index -= child.num_outputs
    raise ValueError("Invalid output_index.")


def make_slice_grid(
    model,
    *,
    dimension: int = 0,
    x_range: tuple[float, float] | None = None,
    step: float | None = None,
    resolution: int | None = None,
    fixed_features: dict[int, float] | None = None,
    reference: Tensor | str | None = None,
    direction: str = "maximize",
    output_index: int | None = None,
) -> Tensor:
    """Generate a raw-space slice from retained training data."""
    model, output_index = _training_model(model, output_index)
    raw = getattr(model, "raw_train_X", None)
    if not isinstance(raw, Tensor):
        raise ValueError("Automatic grids require raw_train_X; provide X explicitly.")
    _inputs(raw, dimension)
    d = raw.shape[1]
    cats = {i % d for i in getattr(model, "cat_dims", ())}
    if reference is None or isinstance(reference, str):
        method = "median" if reference is None else reference
        if method == "median":
            base = raw.median(dim=0).values
        elif method == "mean":
            base = raw.mean(dim=0)
        elif method == "last":
            base = raw[-1].clone()
        elif method == "best":
            y = getattr(model, "raw_train_Y", None)
            if not isinstance(y, Tensor):
                raise ValueError("Best reference requires retained training outcomes.")
            if y.ndim == 1:
                y = y.unsqueeze(-1)
            y = _output(y, len(raw), output_index)
            valid = torch.isfinite(y)
            if not valid.any():
                raise ValueError("Best reference requires finite training outcomes.")
            if direction not in ("maximize", "minimize"):
                raise ValueError("Unknown direction.")
            scores = y.masked_fill(~valid, -torch.inf if direction == "maximize" else torch.inf)
            index = scores.argmax() if direction == "maximize" else scores.argmin()
            base = raw[index].clone()
        else:
            raise ValueError("Unknown reference.")
        if method in ("median", "mean"):
            for i in cats:
                base[i] = raw[:, i].mode().values
    else:
        if reference.shape not in ((d,), (1, d)):
            raise ValueError("reference must describe one input point.")
        base = reference.reshape(d).to(raw).clone()
    for i, value in (fixed_features or {}).items():
        if not 0 <= i < d or i == dimension:
            raise ValueError("Invalid fixed feature index.")
        base[i] = value
    if not torch.isfinite(base).all():
        raise ValueError("Reference must be finite.")
    for i in cats - {dimension}:
        if not (raw[:, i] == base[i]).any():
            raise ValueError("Fixed categorical value is not observed.")
    if step is not None and resolution is not None:
        raise ValueError("Specify step or resolution, not both.")
    lo, hi = (
        x_range
        if x_range is not None
        else (float(raw[:, dimension].min()), float(raw[:, dimension].max()))
    )
    if not float("-inf") < lo <= hi < float("inf"):
        raise ValueError("Invalid x_range.")
    if dimension in cats:
        if step is not None or resolution is not None:
            raise ValueError("Categorical grids use observed levels, not step or resolution.")
        axis = raw[:, dimension].unique(sorted=True)
        axis = axis[(axis >= lo) & (axis <= hi)]
    elif step is not None:
        if not 0 < step < float("inf") or (hi - lo) / step > 10000:
            raise ValueError("Invalid step or excessive grid size.")
        axis = lo + step * torch.arange(
            int((hi - lo) / step + 1e-9) + 1, device=raw.device, dtype=raw.dtype
        )
    else:
        n = 100 if resolution is None else resolution
        if type(n) is not int or not 2 <= n <= 10000:
            raise ValueError("resolution must be between 2 and 10000.")
        axis = torch.linspace(lo, hi, n if hi > lo else 1, device=raw.device, dtype=raw.dtype)
    if not len(axis):
        raise ValueError("No coordinates in the requested range.")
    grid = base.expand(len(axis), d).clone()
    grid[:, dimension] = axis
    return grid


@torch.no_grad()
def prepare_posterior_data(
    model,
    X: Tensor | None = None,
    *,
    x_range: tuple[float, float] | None = None,
    step: float | None = None,
    resolution: int | None = None,
    fixed_features: dict[int, float] | None = None,
    reference: Tensor | str | None = None,
    direction: str = "maximize",
    train_X: Tensor | None = None,
    train_Y: Tensor | None = None,
    candidates: Tensor | None = None,
    show_observations: bool = True,
    point_mode: str = "slice",
    slice_atol: float = 1e-8,
    dimension: int = 0,
    output_index: int | None = None,
    observation_noise: bool = False,
    interval: float | None = 0.95,
    interval_method: str = "gaussian",
    num_samples: int = 1024,
) -> PlotData:
    """Prepare a 1D posterior slice without fitting or moving the model.

    Gaussian intervals require a GPyTorchPosterior. For other posteriors
    supporting rsample, use interval_method="sample". Intervals are marginal,
    not simultaneous. Raw training data are used when available.
    Points are filtered to the slice unless point_mode requests projection.
    """
    training_model, training_index = _training_model(model, output_index)
    if X is None:
        X = make_slice_grid(
            training_model,
            dimension=dimension,
            x_range=x_range,
            step=step,
            resolution=resolution,
            fixed_features=fixed_features,
            reference=reference,
            direction=direction,
            output_index=training_index,
        )
    elif any(v is not None for v in (x_range, step, resolution, fixed_features, reference)):
        raise ValueError("Explicit X cannot be combined with grid generation arguments.")
    X = _ordered(X, dimension)
    if interval is not None and not 0 < interval < 1:
        raise ValueError("interval must be between zero and one.")
    if interval_method not in ("gaussian", "sample"):
        raise ValueError("Unknown interval_method.")
    posterior = _posterior(model, X, observation_noise)
    mean = _output(posterior.mean, len(X), output_index)
    lower = upper = label = None
    if interval is not None:
        if interval_method == "gaussian":
            if not isinstance(posterior, GPyTorchPosterior):
                raise ValueError("Gaussian intervals require a GPyTorchPosterior.")
            std = _output(posterior.variance, len(X), output_index).clamp_min(0).sqrt()
            z = NormalDist().inv_cdf((1 + interval) / 2)
            lower, upper = _vector(mean - z * std), _vector(mean + z * std)
        else:
            if num_samples < 2:
                raise ValueError("num_samples must be at least two.")
            samples = posterior.rsample(torch.Size([num_samples]))
            if samples.ndim != 3 or samples.shape[1:] != posterior.mean.shape:
                raise ValueError("Expected samples of shape s by n by m.")
            index = 0 if output_index is None else output_index
            tail = (1 - interval) / 2
            values = samples[:, :, index]
            lower = _vector(torch.quantile(values, tail, dim=0))
            upper = _vector(torch.quantile(values, 1 - tail, dim=0))
        label = f"{interval:.0%} marginal {interval_method} interval"
    series = [
        PlotSeries(
            "Mean",
            _vector(X[:, dimension]),
            _vector(mean),
            lower=lower,
            upper=upper,
            interval_label=label,
        )
    ]
    if (train_X is None) != (train_Y is None):
        raise ValueError("Provide both train_X and train_Y.")
    if point_mode not in ("slice", "projection", "near_slice"):
        raise ValueError("Unknown point_mode.")
    if not 0 <= slice_atol < float("inf"):
        raise ValueError("slice_atol must be finite and nonnegative.")

    def point_mask(points):
        _inputs(points, dimension)
        if points.shape[1] != X.shape[1]:
            raise ValueError("Point inputs must match the prediction dimension.")
        other = [i for i in range(X.shape[1]) if i != dimension]
        if not other or point_mode == "projection":
            return torch.ones(len(points), dtype=torch.bool, device=points.device)
        atol = slice_atol if point_mode == "near_slice" else 1e-8
        return torch.isclose(points[:, other], X[0, other].to(points), atol=atol, rtol=0).all(-1)

    observation_index = output_index
    if train_X is None and show_observations:
        raw_X = getattr(training_model, "raw_train_X", None)
        raw_Y = getattr(training_model, "raw_train_Y", None)
        if (
            isinstance(raw_X, Tensor)
            and isinstance(raw_Y, Tensor)
            and raw_X.ndim == 2
            and raw_X.shape[1] == X.shape[1]
            and raw_Y.ndim in (1, 2)
            and len(raw_X) == len(raw_Y)
            and (training_index is None or (raw_Y.ndim == 2 and training_index < raw_Y.shape[1]))
        ):
            train_X, train_Y = raw_X, raw_Y
            observation_index = training_index
    if show_observations and train_X is not None:
        _inputs(train_X, dimension)
        if train_X.shape[1] != X.shape[1]:
            raise ValueError("Training inputs must match the prediction dimension.")
        if train_Y.ndim == 1:
            train_Y = train_Y.unsqueeze(-1)
        values = _output(train_Y, len(train_X), observation_index)
        mask = point_mask(train_X) & torch.isfinite(values).to(train_X.device)
        if mask.any():
            series.append(
                PlotSeries(
                    "Observations",
                    _vector(train_X[mask, dimension]),
                    _vector(values[mask.to(values.device)]),
                    kind="scatter",
                )
            )
    if candidates is not None:
        mask = point_mask(candidates)
        selected = candidates[mask].to(X)
        if len(selected):
            prediction = _posterior(model, selected, observation_noise)
            values = _output(prediction.mean, len(selected), output_index)
            series.append(
                PlotSeries(
                    "Candidates",
                    _vector(selected[:, dimension]),
                    _vector(values),
                    kind="scatter",
                )
            )
    target = "Observation" if observation_noise else "Latent"
    fixed = ", ".join(f"x{i}={float(X[0, i]):g}" for i in range(X.shape[1]) if i != dimension)
    title = f"{target} posterior" + (f" ({fixed})" if fixed else "")
    return PlotData(tuple(series), title, f"x{dimension}", "Response")


def _resolve_groups(model, dimension, group_by, group_values, fixed_features):
    """Resolve shared categorical and explicit slice groups."""
    dims = (group_by,) if isinstance(group_by, int) else tuple(group_by)
    raw = getattr(model, "raw_train_X", None)
    if not isinstance(raw, Tensor):
        raise ValueError("Grouped plots require raw_train_X.")
    if (
        not dims
        or len(set(dims)) != len(dims)
        or any(not 0 <= i < raw.shape[1] or i == dimension for i in dims)
    ):
        raise ValueError("Invalid group dimensions.")
    fixed = dict(fixed_features or {})
    if set(fixed).intersection(dims):
        raise ValueError("Group dimensions cannot also be fixed.")
    if group_values is None:
        cats = {i % raw.shape[1] for i in getattr(model, "cat_dims", ())}
        if not set(dims).issubset(cats):
            raise ValueError("Specify group_values for noncategorical dimensions.")
        levels = [raw[:, i].unique().tolist() for i in dims]
        if prod(map(len, levels)) > 50:
            raise ValueError("Specify 1 to 50 distinct groups.")
        groups = list(product(*levels))
    else:
        groups = [
            (v,) if len(dims) == 1 and not isinstance(v, (tuple, list)) else tuple(v)
            for v in group_values
        ]
    if any(len(values) != len(dims) for values in groups):
        raise ValueError("Group values must match group dimensions.")
    if any(not isfinite(value) for values in groups for value in values):
        raise ValueError("Group values must be finite.")
    if not groups or len(groups) > 50 or len(set(groups)) != len(groups):
        raise ValueError("Specify 1 to 50 distinct groups.")
    return dims, groups, fixed


def _group_label(dims, values, names=None):
    labels = [str(float(v)).removesuffix(".0") for v in values]
    return ", ".join(
        f"{names[i] if names else f'x{i}'}={label}" for i, label in zip(dims, labels, strict=True)
    )


def _group_palette(backend):
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    elif backend == "plotly":
        from plotly.colors import qualitative

        palette = qualitative.Plotly
    else:
        raise ValueError("Unknown backend.")
    return palette


def _group_style(settings, item, label, color, backend):
    if backend == "matplotlib":
        if not {"color", "c", "facecolor", "facecolors"}.intersection(settings):
            settings["color"] = color
    else:
        key = "line" if item.kind == "line" else "marker"
        nested = dict(settings.get(key, {}))
        if f"{key}_color" not in settings:
            nested.setdefault("color", color)
        settings[key] = nested
        settings.setdefault("legendgroup", label)
    return settings


def plot_posterior(
    model=None,
    X=None,
    *,
    study=None,
    data=None,
    mean_kwargs=None,
    observation_kwargs=None,
    candidate_kwargs=None,
    interval_kwargs=None,
    group_by=None,
    group_values=None,
    output_index=None,
    layout="subplots",
    output_names=None,
    columns=2,
    **kwargs,
):
    """Plot a posterior directly or redraw previously prepared data.

    An integer output_index returns the original Axes or Figure. A sequence or
    "all" selects outputs in order. With layout="subplots", Matplotlib returns
    (figure, 2D axes); Plotly returns a Figure. layout="overlay" shares one axis.
    output_names labels selected outputs; columns and figsize arrange subplots.
    Preparation arguments are explicit in prepare_posterior_data; remaining
    keyword arguments are passed to the common renderer.
    """
    names = None
    if study is not None:
        names, group_by = resolve_slice(study, model, X, data, group_by, kwargs)
        model = study.model
    selection = _selection(model, output_index, output_names, layout, columns)

    def draw(index, options, renderer=render_plot):
        if index is not None:
            options["output_index"] = index
        return _draw_posterior(
            model,
            X,
            data,
            mean_kwargs,
            observation_kwargs,
            candidate_kwargs,
            interval_kwargs,
            group_by,
            group_values,
            options,
            study,
            names,
            renderer,
        )

    with torch.random.fork_rng(devices=[], enabled=study is not None):
        if selection is None:
            return draw(output_index, kwargs)
        if layout == "overlay":
            return _overlay_outputs(selection, draw, kwargs)

        def panel(item, options):
            index, label = item

            def renderer(data, **options):
                return render_plot(
                    replace(data, title=f"{label}: {data.title}", ylabel=label), **options
                )

            return draw(index, options, renderer)

        return _panel_figure(selection, panel, columns, kwargs)


def _overlay_outputs(selection, draw, options):
    """Merge prepared series with output-qualified names before rendering once."""
    series, styles, bands = [], {}, {}
    render_options = {}
    backend = options.get("backend", "matplotlib")
    palette = _group_palette(backend)
    for index, (output, label) in enumerate(selection):

        def collect(
            data, series_kwargs=None, interval_kwargs=None, *, index=index, label=label, **remaining
        ):
            render_options.update(remaining)
            for item in data.series:
                name = f"{label}: {item.name}"
                series.append(replace(item, name=name))
                settings = dict((series_kwargs or {}).get(item.name, {}))
                styles[name] = _group_style(
                    settings, item, label, palette[index % len(palette)], backend
                )
                if backend == "plotly":
                    styles[name]["legendgroup"] = f"{label}: {styles[name]['legendgroup']}"
                # Group colours remain consistent; line patterns distinguish outputs.
                if item.kind == "line":
                    if backend == "matplotlib":
                        if "ls" not in styles[name]:
                            styles[name].setdefault("linestyle", ("-", "--", ":", "-.")[index % 4])
                    elif "line_dash" not in styles[name]:
                        styles[name]["line"].setdefault(
                            "dash", ("solid", "dash", "dot", "dashdot")[index % 4]
                        )
                if item.lower is not None:
                    band = dict((interval_kwargs or {}).get(item.name, {}))
                    if backend == "plotly":
                        band["legendgroup"] = styles[name]["legendgroup"]
                        band.setdefault("showlegend", False)
                    else:
                        band.setdefault("label", "_nolegend_")
                    bands[name] = band
            return data

        data = draw(output, dict(options), collect)
    return render_plot(
        PlotData(tuple(series), f"{data.title}: outputs", data.xlabel, "Response"),
        series_kwargs=styles,
        interval_kwargs=bands,
        **render_options,
    )


def _draw_posterior(
    model,
    X,
    data,
    mean_kwargs,
    observation_kwargs,
    candidate_kwargs,
    interval_kwargs,
    group_by,
    group_values,
    kwargs,
    study,
    names,
    renderer=render_plot,
):
    if group_by is not None:
        if model is None or X is not None or data is not None:
            raise ValueError("Grouped plots require a model and automatic grids.")
        training_model, _ = _training_model(model, kwargs.get("output_index"))
        dimension = kwargs.get("dimension", 0)
        dims, groups, fixed = _resolve_groups(
            training_model, dimension, group_by, group_values, kwargs.pop("fixed_features", None)
        )
        prep_keys = {
            "x_range",
            "step",
            "resolution",
            "reference",
            "direction",
            "train_X",
            "train_Y",
            "candidates",
            "show_observations",
            "point_mode",
            "slice_atol",
            "dimension",
            "output_index",
            "observation_noise",
            "interval",
            "interval_method",
            "num_samples",
        }
        prep = {k: kwargs.pop(k) for k in tuple(kwargs) if k in prep_keys}
        series = []
        styles = dict(kwargs.pop("series_kwargs", {}) or {})
        bands = {}
        backend = kwargs.get("backend", "matplotlib")
        palette = _group_palette(backend)
        for index, values in enumerate(groups):
            if len(values) != len(dims):
                raise ValueError("Group values must match group dimensions.")
            label = _group_label(dims, values, names)
            panel = prepare_posterior_data(
                model,
                fixed_features={**fixed, **dict(zip(dims, values, strict=True))},
                **prep,
            )
            panel = objective_scale(panel, study, names, dimension)
            for item in panel.series:
                name = label if item.name == "Mean" else f"{label}: {item.name}"
                series.append(replace(item, name=name))
                options = {
                    "Mean": mean_kwargs,
                    "Observations": observation_kwargs,
                    "Candidates": candidate_kwargs,
                }.get(item.name)
                settings = {**(options or {}), **styles.get(name, {})}
                settings = _group_style(
                    settings, item, label, palette[index % len(palette)], backend
                )
                styles[name] = settings
                if item.lower is not None:
                    band = dict(interval_kwargs or {})
                    if backend == "matplotlib":
                        band.setdefault("label", "_nolegend_")
                    else:
                        band.setdefault("showlegend", False)
                        band.setdefault("legendgroup", label)
                    bands[name] = band
        return renderer(
            PlotData(tuple(series), "Grouped posterior", panel.xlabel, "Response"),
            series_kwargs=styles,
            interval_kwargs=bands,
            **kwargs,
        )
    if group_values is not None:
        raise ValueError("group_values requires group_by.")
    preparation = {}
    for key in (
        "x_range",
        "step",
        "resolution",
        "fixed_features",
        "reference",
        "direction",
        "train_X",
        "train_Y",
        "candidates",
        "show_observations",
        "point_mode",
        "slice_atol",
        "dimension",
        "output_index",
        "observation_noise",
        "interval",
        "interval_method",
        "num_samples",
    ):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if model is None:
            raise ValueError("Provide model or prepared data.")
        data = prepare_posterior_data(model, X, **preparation)
        data = objective_scale(data, study, names, preparation.get("dimension", 0))
    elif model is not None or X is not None or preparation:
        raise ValueError("Prepared data cannot be combined with prediction arguments.")
    styles = dict(kwargs.pop("series_kwargs", {}) or {})
    for name, options in (
        ("Mean", mean_kwargs),
        ("Observations", observation_kwargs),
        ("Candidates", candidate_kwargs),
    ):
        if options is not None:
            styles[name] = {**styles.get(name, {}), **options}
    bands = None if interval_kwargs is None else {"Mean": interval_kwargs}
    return renderer(data, series_kwargs=styles, interval_kwargs=bands, **kwargs)


def plot_posterior_slices(
    model=None,
    *,
    study=None,
    dimensions=None,
    columns: int = 2,
    ranges=None,
    fixed_features=None,
    **kwargs,
):
    """Render coordinate slices as Matplotlib axes or a Plotly figure."""

    names = None
    if study is not None:
        names, axis = study_axes(study, model, kwargs.get("X"), kwargs.get("data"), kwargs)

        def indices(keys):
            return tuple(axis(k) for k in ((keys,) if isinstance(keys, (str, int)) else keys))

        if kwargs.get("group_by") is not None:
            kwargs["group_by"] = indices(kwargs["group_by"])
        fixed_features = map_axes(fixed_features, axis)
        ranges = dict(enumerate(study.search_space.bounds.values())) | (
            map_axes(ranges, axis) or {}
        )
        if dimensions is None:
            excluded = set(fixed_features or {}) | set(kwargs.get("group_by") or ())
            dimensions = [i for i in range(len(names)) if i not in excluded]
        else:
            dimensions = indices(dimensions)
            if set(dimensions).intersection(fixed_features or {}):
                raise ValueError("Cannot fix a plotted dimension.")
        model = study.model
    output_index = kwargs.pop("output_index", None)
    output_names = kwargs.pop("output_names", None)
    layout = kwargs.pop("layout", "subplots")
    selection = _selection(model, output_index, output_names, layout, columns)
    first = selection[0][0] if selection else output_index
    training_model, _ = _training_model(model, first)
    raw = getattr(training_model, "raw_train_X", None)
    if not isinstance(raw, Tensor):
        raise ValueError("Automatic slices require raw_train_X.")
    _inputs(raw, 0)
    dims = list(range(raw.shape[1])) if dimensions is None else list(dimensions)
    group_by = kwargs.get("group_by")
    if group_by is not None:
        grouped = {group_by} if isinstance(group_by, int) else set(group_by)
        if dimensions is None:
            dims = [dim for dim in dims if dim not in grouped]
        elif grouped.intersection(dims):
            raise ValueError("Slice dimensions cannot also be group dimensions.")
    if not dims or len(set(dims)) != len(dims) or columns < 1:
        raise ValueError("Specify distinct dimensions and positive columns.")
    if any(not 0 <= i < raw.shape[1] for i in dims):
        raise ValueError("Invalid input dimension.")
    cats = {i % raw.shape[1] for i in getattr(training_model, "cat_dims", ())}
    if kwargs.get("step") is not None and kwargs.get("resolution") is not None:
        raise ValueError("Specify step or resolution, not both.")

    panels = [
        (dim, item)
        for dim in dims
        for item in (selection if selection and layout == "subplots" else [None])
    ]

    def draw(panel, options):
        dim, item = panel
        options = dict(options)
        if dim in cats:
            options.pop("step", None)
            options.pop("resolution", None)
        fixed = {i: v for i, v in (fixed_features or {}).items() if i != dim}
        if item is not None:
            index, label = item
            style_options = {"ylabel": label}
            options = {**style_options, **options}
        else:
            index = output_index
            label = None
        result = plot_posterior(
            model if study is None else None,
            study=study,
            dimension=dim,
            x_range=(ranges or {}).get(dim),
            fixed_features=fixed,
            output_index=index,
            layout=layout,
            output_names=output_names if item is None else None,
            **options,
        )
        if label is not None:
            if options.get("backend") == "plotly":
                result.update_layout(title_text=f"{label}: {result.layout.title.text}")
            else:
                result.set_title(f"{label}: {result.get_title()}")
        elif selection is None and options.get("backend") == "plotly":
            result.update_layout(title_text=names[dim] if names else f"x{dim}")
        return result

    return _panel_figure(panels, draw, columns, kwargs)


@torch.no_grad()
def prepare_posterior_samples_data(
    model,
    X: Tensor,
    *,
    num_samples: int = 10,
    dimension: int = 0,
    output_index: int | None = None,
    observation_noise: bool = False,
) -> PlotData:
    """Draw joint posterior paths across all supplied coordinates."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    X = _ordered(X, dimension)
    posterior = _posterior(model, X, observation_noise)
    samples = posterior.rsample(torch.Size([num_samples]))
    if samples.ndim != 3 or samples.shape[:2] != (num_samples, len(X)):
        raise ValueError("Expected samples of shape s by n by m.")
    return _sample_data(X, samples, dimension, output_index, observation_noise)


def _sample_data(X, samples, dimension, output_index, observation_noise):
    series = tuple(
        PlotSeries(
            f"Sample {i + 1}",
            _vector(X[:, dimension]),
            _vector(_output(sample, len(X), output_index)),
        )
        for i, sample in enumerate(samples)
    )
    target = "Observation" if observation_noise else "Latent"
    return PlotData(series, f"{target} posterior samples", f"x{dimension}", "Response")


def plot_posterior_samples(
    model=None,
    X=None,
    *,
    data=None,
    num_samples=10,
    dimension=0,
    output_index=None,
    observation_noise=False,
    layout="subplots",
    output_names=None,
    columns=2,
    **kwargs,
):
    """Render joint posterior sample paths."""
    selection = _selection(model, output_index, output_names, layout, columns)
    if selection is not None:
        if X is None or data is not None:
            raise ValueError("Multiple outputs require model and X.")
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        X = _ordered(X, dimension)
        with torch.no_grad():
            samples = _posterior(model, X, observation_noise).rsample(torch.Size([num_samples]))
        if samples.ndim != 3 or samples.shape[:2] != (num_samples, len(X)):
            raise ValueError("Expected samples of shape s by n by m.")

        def draw(index, options, renderer=render_plot):
            panel = _sample_data(X, samples, dimension, index, observation_noise)
            return renderer(panel, **options)

        if layout == "overlay":
            return _overlay_outputs(selection, draw, kwargs)

        def panel(item, options):
            index, label = item
            prepared = _sample_data(X, samples, dimension, index, observation_noise)
            return render_plot(
                replace(prepared, title=f"{label}: {prepared.title}", ylabel=label), **options
            )

        return _panel_figure(selection, panel, columns, kwargs)
    if data is None:
        if model is None or X is None:
            raise ValueError("Provide model and X, or prepared data.")
        data = prepare_posterior_samples_data(
            model,
            X,
            num_samples=num_samples,
            dimension=dimension,
            output_index=output_index,
            observation_noise=observation_noise,
        )
    elif model is not None or X is not None:
        raise ValueError("Prepared data cannot be combined with model inputs.")
    return render_plot(data, **kwargs)


@torch.no_grad()
def prepare_prediction_surface_data(
    model,
    bounds: Tensor | None = None,
    *,
    dimensions: tuple[int, int] = (0, 1),
    fixed_values: Tensor | None = None,
    fixed_features: dict[int, float] | None = None,
    reference: Tensor | str | None = None,
    resolution: int = 40,
    output_index: int | None = None,
    statistic: str = "mean",
    observation_noise: bool = False,
    candidates: Tensor | None = None,
    show_observations: bool = False,
    point_mode: str = "slice",
    slice_atol: float = 1e-8,
) -> FieldPlotData:
    """Evaluate a rectangular two-dimensional slice using the native posterior.

    Independent pointwise moments are evaluated as t-batches of q=1, avoiding
    construction of a joint covariance matrix over the full grid.
    """
    training_model, training_index = _training_model(model, output_index)
    if bounds is None:
        raw = getattr(training_model, "raw_train_X", None)
        if not isinstance(raw, Tensor):
            raise ValueError("Automatic bounds require raw_train_X.")
        _inputs(raw, 0)
        bounds = torch.stack((raw.amin(dim=0), raw.amax(dim=0)))
        if fixed_values is None and reference is None:
            reference = "median"
    if bounds.ndim != 2 or bounds.shape[0] != 2:
        raise ValueError("bounds must have shape 2 by d.")
    if not bounds.is_floating_point() or not torch.isfinite(bounds).all():
        raise ValueError("bounds must be finite floating-point values.")
    d = bounds.shape[1]
    a, b = dimensions
    if a == b or not 0 <= a < d or not 0 <= b < d:
        raise ValueError("Choose two distinct valid dimensions.")
    if (bounds[0] > bounds[1]).any() or any(bounds[0, i] >= bounds[1, i] for i in dimensions):
        raise ValueError("Invalid bounds.")
    if type(resolution) is not int or not 2 <= resolution <= 256:
        raise ValueError("resolution must be an integer between 2 and 256.")
    if statistic not in ("mean", "variance", "std"):
        raise ValueError("statistic must be mean, variance or std.")
    if fixed_features is not None or reference is not None:
        if fixed_values is not None:
            raise ValueError("Specify fixed_values or reference/fixed_features, not both.")
        if any(i in dimensions for i in (fixed_features or {})):
            raise ValueError("Cannot fix a plotted dimension.")
        fixed_values = make_slice_grid(
            training_model,
            dimension=a,
            reference=reference,
            fixed_features=fixed_features,
            output_index=training_index,
        )[0]
    cats = {i % d for i in getattr(training_model, "cat_dims", ())}
    if cats.intersection(dimensions):
        raise ValueError("Continuous surfaces cannot vary categorical dimensions.")
    if fixed_values is None:
        if d > 2:
            raise ValueError("Provide fixed_values for omitted dimensions.")
        fixed_values = bounds[0]
    if fixed_values.shape != (d,) or not torch.isfinite(fixed_values).all():
        raise ValueError("fixed_values must be a finite d-vector.")
    fixed_values = fixed_values.to(bounds)
    other = [i for i in range(d) if i not in dimensions]
    if (
        other
        and (
            (fixed_values[other] < bounds[0, other]) | (fixed_values[other] > bounds[1, other])
        ).any()
    ):
        raise ValueError("Fixed coordinates must lie within bounds.")
    x = torch.linspace(
        bounds[0, a], bounds[1, a], resolution, device=bounds.device, dtype=bounds.dtype
    )
    y = torch.linspace(
        bounds[0, b], bounds[1, b], resolution, device=bounds.device, dtype=bounds.dtype
    )
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    X = fixed_values.expand(resolution**2, d).clone()
    X[:, a], X[:, b] = xx.flatten(), yy.flatten()
    chunks = []
    for part in X.split(512):
        posterior = _posterior(model, part.unsqueeze(-2), observation_noise)
        values = posterior.mean if statistic == "mean" else posterior.variance
        if values.ndim != 3 or values.shape[:2] != (len(part), 1):
            raise ValueError("Expected unbatched model and pointwise posterior moments.")
        values = _output(values[:, 0, :], len(part), output_index)
        if statistic == "std":
            values = values.clamp_min(0).sqrt()
        chunks.append(values)
    z = torch.cat(chunks).reshape(resolution, resolution)
    target = "Observation" if observation_noise else "Latent"
    fixed = ", ".join(f"x{i}={float(fixed_values[i]):g}" for i in other)
    title = f"{target} posterior {statistic}" + (f" ({fixed})" if fixed else "")
    if point_mode not in ("slice", "projection", "near_slice"):
        raise ValueError("Unknown point_mode.")
    if not 0 <= slice_atol < float("inf"):
        raise ValueError("Invalid slice_atol.")
    points = []
    observed = getattr(training_model, "raw_train_X", None) if show_observations else None
    for name, coordinates in (("Observations", observed), ("Candidates", candidates)):
        if coordinates is None:
            continue
        _inputs(coordinates, a)
        if coordinates.shape[1] != d:
            raise ValueError("Point inputs must match the prediction dimension.")
        if other and point_mode != "projection":
            atol = slice_atol if point_mode == "near_slice" else 1e-8
            mask = torch.isclose(
                coordinates[:, other], fixed_values[other].to(coordinates), atol=atol, rtol=0
            ).all(-1)
            coordinates = coordinates[mask]
        if len(coordinates):
            points.append(
                PlotSeries(
                    name, _vector(coordinates[:, a]), _vector(coordinates[:, b]), kind="scatter"
                )
            )
    return FieldPlotData(
        _vector(x),
        _vector(y),
        tuple(_vector(row) for row in z),
        title,
        f"x{a}",
        f"x{b}",
        statistic,
        tuple(points),
    )


def plot_prediction_surface(
    model=None,
    bounds=None,
    *,
    study=None,
    data=None,
    output_index=None,
    layout="subplots",
    output_names=None,
    columns=2,
    **kwargs,
):
    """Draw a posterior heatmap, contour or 3D surface."""
    selection = _selection(
        study.model
        if study is not None
        and (isinstance(output_index, (str, list, tuple)) or output_names is not None)
        else model,
        output_index,
        output_names,
        layout,
        columns,
    )
    if selection is not None:
        if data is not None:
            raise ValueError("Multiple outputs require model inputs.")
        if layout == "overlay":
            raise ValueError("Scalar fields require layout='subplots'.")

        def panel(item, options):
            index, label = item
            result = plot_prediction_surface(
                model, bounds, study=study, output_index=index, **options
            )
            if options.get("backend") == "plotly":
                result.update_layout(title_text=f"{label}: {result.layout.title.text}")
            else:
                result.set_title(f"{label}: {result.get_title()}")
            return result

        return _panel_figure(
            selection, panel, columns, kwargs, surface=kwargs.get("kind") == "surface"
        )
    if output_index is not None:
        kwargs["output_index"] = output_index
    if study is not None:
        names, axis = study_axes(study, model, None, data, kwargs)
        dims = tuple(axis(i) for i in kwargs.get("dimensions", (0, 1)))
        if len(set(dims)) != 2 or len(dims) != 2:
            raise ValueError("Choose two distinct Study dimensions.")
        kwargs["dimensions"] = dims
        kwargs["fixed_features"] = map_axes(kwargs.get("fixed_features"), axis)
        if bounds is None:
            bounds = torch.tensor(list(study.search_space.bounds.values()), dtype=torch.double).T
        if kwargs.get("fixed_values") is None and kwargs.get("reference") is None:
            kwargs["reference"] = "median"
        model = study.model
    preparation = {}
    for key in (
        "dimensions",
        "fixed_values",
        "fixed_features",
        "reference",
        "resolution",
        "output_index",
        "statistic",
        "observation_noise",
        "candidates",
        "show_observations",
        "point_mode",
        "slice_atol",
    ):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if model is None:
            raise ValueError("Provide model or prepared data.")
        data = prepare_prediction_surface_data(model, bounds, **preparation)
    elif model is not None or bounds is not None or preparation:
        raise ValueError("Prepared data cannot be combined with model inputs.")
    if study is not None:
        z = data.z
        if study.direction == "minimize" and preparation.get("statistic", "mean") == "mean":
            z = tuple(tuple(-value for value in row) for row in z)
        data = replace(data, xlabel=names[dims[0]], ylabel=names[dims[1]], z=z)
    return render_field(data, **kwargs)


@torch.no_grad()
def prepare_covariance_data(
    model,
    X: Tensor,
    *,
    output_index: int | None = None,
    observation_noise: bool = False,
    correlation: bool = False,
) -> FieldPlotData:
    """Prepare joint covariance of one output from a native Gaussian posterior."""
    _inputs(X, 0)
    if len(X) > 1024:
        raise ValueError("Covariance visualization supports at most 1024 points.")
    if output_index is not None and not 0 <= output_index < model.num_outputs:
        raise ValueError("Invalid output_index.")
    if output_index is None and model.num_outputs != 1:
        raise ValueError("Specify output_index for multi-output predictions.")
    if getattr(model, "training", False):
        raise ValueError("Call model.eval() before visualization.")
    posterior = model.posterior(
        X,
        output_indices=None if output_index is None else [output_index],
        observation_noise=observation_noise,
    )
    if not isinstance(posterior, GPyTorchPosterior):
        raise ValueError("Covariance visualization requires a Gaussian posterior.")
    cov = posterior.distribution.covariance_matrix
    if cov.shape != (len(X), len(X)):
        raise ValueError("Expected an unbatched single-output covariance matrix.")
    if correlation:
        std = cov.diagonal().clamp_min(0).sqrt()
        if (std <= 0).any():
            raise ValueError("Correlation is undefined for zero variance.")
        cov = cov / (std[:, None] * std[None, :])
    axis = tuple(float(i) for i in range(len(X)))
    label = "Correlation" if correlation else "Covariance"
    target = "Observation" if observation_noise else "Latent"
    return FieldPlotData(
        axis,
        axis,
        tuple(_vector(row) for row in cov),
        f"{target} posterior {label.lower()}",
        "Point",
        "Point",
        label,
    )


def plot_covariance(model=None, X=None, *, data=None, **kwargs):
    """Draw a joint posterior covariance or correlation matrix."""
    preparation = {}
    for key in ("output_index", "observation_noise", "correlation"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if model is None or X is None:
            raise ValueError("Provide model and X, or prepared data.")
        data = prepare_covariance_data(model, X, **preparation)
    elif model is not None or X is not None or preparation:
        raise ValueError("Prepared data cannot be combined with model inputs.")
    return render_field(data, **kwargs)


@torch.no_grad()
def prepare_kernel_data(kernel, X: Tensor, *, X2: Tensor | None = None) -> FieldPlotData:
    """Evaluate a supplied GPyTorch kernel on explicit kernel-space coordinates."""
    _inputs(X, 0)
    X2 = X if X2 is None else _inputs(X2, 0)
    if X.shape[1] != X2.shape[1] or max(len(X), len(X2)) > 1024:
        raise ValueError("Kernel inputs must align and contain at most 1024 points each.")
    values = kernel(X, X2)
    if not isinstance(values, Tensor):
        values = values.to_dense()
    if values.shape != (len(X), len(X2)):
        raise ValueError("Expected an unbatched scalar kernel matrix.")
    return FieldPlotData(
        tuple(float(i) for i in range(len(X2))),
        tuple(float(i) for i in range(len(X))),
        tuple(_vector(row) for row in values),
        "Kernel matrix",
        "Point (X2)",
        "Point (X)",
        "Kernel value",
    )


def plot_kernel(kernel=None, X=None, *, X2=None, data=None, **kwargs):
    """Draw a kernel matrix without assuming a model's internal transforms."""
    if data is None:
        if kernel is None or X is None:
            raise ValueError("Provide kernel and X, or prepared data.")
        data = prepare_kernel_data(kernel, X, X2=X2)
    elif kernel is not None or X is not None or X2 is not None:
        raise ValueError("Prepared data cannot be combined with kernel inputs.")
    return render_field(data, **kwargs)


def plot_uncertainty(model=None, bounds=None, *, study=None, data=None, statistic="std", **kwargs):
    """Draw a two-dimensional posterior uncertainty slice."""
    if statistic not in ("std", "variance"):
        raise ValueError("Uncertainty statistic must be std or variance.")
    if data is not None:
        return plot_prediction_surface(model, bounds, study=study, data=data, **kwargs)
    return plot_prediction_surface(model, bounds, study=study, statistic=statistic, **kwargs)
