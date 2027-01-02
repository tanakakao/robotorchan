"""Acquisition visualization using native scalar q-batch evaluations."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._gp import (
    _group_label,
    _group_palette,
    _group_style,
    _inputs,
    _ordered,
    _resolve_groups,
    _vector,
    make_slice_grid,
)
from robotorchan.visualization._render import render_plot
from robotorchan.visualization._study import map_axes, resolve_slice, study_axes


def _evaluate(acq_func, batches, *, chunk_size=None, enable_grad=False):
    if batches.ndim != 3 or not all(batches.shape):
        raise ValueError("Expected nonempty acquisition batches of shape n by q by d.")
    if not batches.is_floating_point() or not torch.isfinite(batches).all():
        raise ValueError("Acquisition inputs must be finite floating-point values.")
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1):
        raise ValueError("chunk_size must be a positive integer.")
    model = getattr(acq_func, "model", None)
    if getattr(model, "training", False):
        raise ValueError("Call model.eval() before visualization.")
    results = []
    with torch.set_grad_enabled(enable_grad):
        for part in batches.split(chunk_size or len(batches)):
            values = acq_func(part)
            if values.shape != (len(part),):
                raise ValueError("Acquisition must return one scalar per candidate batch.")
            results.append(values.detach())
    return torch.cat(results)


def _batches(points, companions):
    if companions is None:
        return points.unsqueeze(-2)
    _inputs(companions, 0)
    if companions.shape[-1] != points.shape[-1]:
        raise ValueError("Companion candidates must match input dimensionality.")
    if companions.dtype != points.dtype or companions.device != points.device:
        raise ValueError("Companions must match input dtype and device.")
    fixed = companions.expand(len(points), *companions.shape)
    return torch.cat((points.unsqueeze(-2), fixed), dim=-2)


def _slice_title(acq_func, points, dimensions, companions):
    name = type(acq_func).__name__
    q = 1 if companions is None else 1 + len(companions)
    other = [i for i in range(points.shape[-1]) if i not in dimensions]
    fixed = ", ".join(f"x{i}={float(points[0, i]):g}" for i in other)
    title = f"{name} (q={q})"
    return title + (f", {fixed}" if fixed else "")


def prepare_acquisition_data(
    acq_func,
    X: Tensor | None = None,
    *,
    dimension=0,
    x_range=None,
    step=None,
    resolution=None,
    fixed_features=None,
    reference=None,
    direction="maximize",
    companions=None,
    candidates=None,
    observations=None,
    show_observations=False,
    point_mode=None,
    slice_atol=1e-8,
    chunk_size=None,
    enable_grad=False,
):
    """Evaluate a 1D slice as q=1, or q>1 with explicit fixed companions.

    Markers are scored with the same batch semantics as the curve and must
    lie on the selected slice by default. Explicit point_mode enables filtering
    or projection; projected markers are scored at their original coordinates.
    Existing acquisition pending points are not
    replaced. By default the entire grid is evaluated in one call.
    """
    if X is None:
        X = make_slice_grid(
            getattr(acq_func, "model", None),
            dimension=dimension,
            x_range=x_range,
            step=step,
            resolution=resolution,
            fixed_features=fixed_features,
            reference=reference,
            direction=direction,
        )
    elif any(v is not None for v in (x_range, step, resolution, fixed_features, reference)):
        raise ValueError("Explicit X cannot be combined with grid generation arguments.")
    X = _ordered(X, dimension)
    other = [i for i in range(X.shape[-1]) if i != dimension]
    if point_mode not in (None, "slice", "near_slice", "projection"):
        raise ValueError("Unknown point_mode.")
    if not 0 <= slice_atol < float("inf"):
        raise ValueError("Invalid slice_atol.")
    if observations is None and show_observations:
        observations = getattr(getattr(acq_func, "model", None), "raw_train_X", None)
        if point_mode is None:
            point_mode = "slice"
    groups = [("Acquisition", X, "line")]
    for name, points in (("Observations", observations), ("Candidates", candidates)):
        if points is None:
            continue
        _inputs(points, dimension)
        if points.shape[-1] != X.shape[-1]:
            raise ValueError("Marker dimensionality must match the slice.")
        if points.dtype != X.dtype or points.device != X.device:
            raise ValueError("Markers must match grid dtype and device.")
        if other and point_mode != "projection":
            if point_mode is None:
                if not torch.equal(points[:, other], X[:1, other].expand_as(points[:, other])):
                    raise ValueError("Markers must lie on the selected slice.")
            else:
                atol = slice_atol if point_mode == "near_slice" else 1e-8
                mask = torch.isclose(points[:, other], X[0, other], atol=atol, rtol=0).all(-1)
                points = points[mask]
        if len(points):
            groups.append((name, points, "scatter"))
    points = torch.cat([group[1] for group in groups])
    values = _evaluate(
        acq_func, _batches(points, companions), chunk_size=chunk_size, enable_grad=enable_grad
    )
    series = []
    offset = 0
    for name, part, kind in groups:
        score = values[offset : offset + len(part)]
        series.append(PlotSeries(name, _vector(part[:, dimension]), _vector(score), kind=kind))
        offset += len(part)
    return PlotData(
        tuple(series),
        _slice_title(acq_func, X, (dimension,), companions),
        f"x{dimension}",
        "Acquisition value",
    )


def plot_acquisition(
    acq_func=None, X=None, *, study=None, data=None, group_by=None, group_values=None, **kwargs
):
    """Draw a native acquisition slice or redraw prepared numerical data."""
    names = None
    if study is not None:
        names, group_by = resolve_slice(study, acq_func, X, data, group_by, kwargs)
        acq_func = study.acquisition
    with torch.random.fork_rng(devices=[], enabled=study is not None):
        return _draw_acquisition(acq_func, X, data, group_by, group_values, kwargs, study, names)


def _draw_acquisition(acq_func, X, data, group_by, group_values, kwargs, study, names):
    preparation = {}
    for key in (
        "dimension",
        "x_range",
        "step",
        "resolution",
        "fixed_features",
        "reference",
        "direction",
        "companions",
        "candidates",
        "observations",
        "show_observations",
        "point_mode",
        "slice_atol",
        "chunk_size",
        "enable_grad",
    ):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if group_by is not None:
        if acq_func is None or X is not None or data is not None:
            raise ValueError("Grouped plots require an acquisition and automatic grids.")
        dimension = preparation.get("dimension", 0)
        dims, groups, fixed = _resolve_groups(
            getattr(acq_func, "model", None),
            dimension,
            group_by,
            group_values,
            preparation.pop("fixed_features", None),
        )
        series = []
        styles = dict(kwargs.pop("series_kwargs", {}) or {})
        backend = kwargs.get("backend", "matplotlib")
        palette = _group_palette(backend)
        preparation.setdefault("point_mode", "slice")
        for index, values in enumerate(groups):
            if len(values) != len(dims):
                raise ValueError("Group values must match group dimensions.")
            label = _group_label(dims, values, names)
            panel = prepare_acquisition_data(
                acq_func,
                fixed_features={**fixed, **dict(zip(dims, values, strict=True))},
                **preparation,
            )
            for item in panel.series:
                name = label if item.name == "Acquisition" else f"{label}: {item.name}"
                series.append(replace(item, name=name))
                styles[name] = _group_style(
                    dict(styles.get(name, {})), item, label, palette[index % len(palette)], backend
                )
        return render_plot(
            PlotData(
                tuple(series),
                type(acq_func).__name__,
                names[dimension] if names else f"x{dimension}",
                "Acquisition value",
            ),
            series_kwargs=styles,
            **kwargs,
        )
    if group_values is not None:
        raise ValueError("group_values requires group_by.")
    if data is None:
        if acq_func is None:
            raise ValueError("Provide acq_func or prepared data.")
        data = prepare_acquisition_data(acq_func, X, **preparation)
    elif acq_func is not None or X is not None or preparation:
        raise ValueError("Prepared data cannot be combined with acquisition inputs.")
    if names:
        data = replace(data, xlabel=names[preparation["dimension"]])
    return render_plot(data, **kwargs)


def prepare_acquisition_batches_data(acq_func, batches: Tensor, *, enable_grad=False):
    """Score explicit joint candidate sets; one score per set, never per point."""
    values = _evaluate(acq_func, batches, enable_grad=enable_grad)
    indices = tuple(float(i) for i in range(len(batches)))
    return PlotData(
        (PlotSeries("Joint acquisition", indices, _vector(values), kind="scatter"),),
        f"{type(acq_func).__name__} (q={batches.shape[-2]})",
        "Candidate set index",
        "Joint acquisition value",
    )


def plot_acquisition_batches(
    acq_func=None, batches=None, *, data=None, enable_grad=False, **kwargs
):
    """Compare scalar acquisition values for explicitly supplied q-batches."""
    if data is None:
        if acq_func is None or batches is None:
            raise ValueError("Provide acq_func and batches, or prepared data.")
        data = prepare_acquisition_batches_data(acq_func, batches, enable_grad=enable_grad)
    elif acq_func is not None or batches is not None or enable_grad:
        raise ValueError("Prepared data cannot be combined with acquisition inputs.")
    return render_plot(data, **kwargs)


def prepare_acquisition_surface_data(
    acq_func,
    bounds: Tensor | None = None,
    *,
    dimensions=(0, 1),
    fixed_values=None,
    fixed_features=None,
    reference=None,
    resolution=40,
    companions=None,
    candidates=None,
    show_observations=False,
    point_mode="slice",
    slice_atol=1e-8,
    chunk_size=None,
    enable_grad=False,
):
    """Prepare a continuous two-dimensional acquisition slice."""
    model = getattr(acq_func, "model", None)
    if bounds is None:
        raw = getattr(model, "raw_train_X", None)
        if not isinstance(raw, Tensor):
            raise ValueError("Automatic bounds require raw_train_X.")
        _inputs(raw, 0)
        bounds = torch.stack((raw.amin(dim=0), raw.amax(dim=0)))
        if fixed_values is None and reference is None:
            reference = "median"
    if bounds.ndim != 2 or bounds.shape[0] != 2 or not bounds.is_floating_point():
        raise ValueError("bounds must be a floating-point 2 by d tensor.")
    if not torch.isfinite(bounds).all() or (bounds[0] > bounds[1]).any():
        raise ValueError("Invalid bounds.")
    a, b = dimensions
    d = bounds.shape[-1]
    if a == b or not 0 <= a < d or not 0 <= b < d:
        raise ValueError("Choose two distinct valid dimensions.")
    if any(bounds[0, i] >= bounds[1, i] for i in dimensions):
        raise ValueError("Selected bounds must have positive width.")
    if type(resolution) is not int or not 2 <= resolution <= 256:
        raise ValueError("resolution must be an integer between 2 and 256.")
    if fixed_features is not None or reference is not None:
        if fixed_values is not None:
            raise ValueError("Specify fixed_values or reference/fixed_features, not both.")
        if any(i in dimensions for i in (fixed_features or {})):
            raise ValueError("Cannot fix a plotted dimension.")
        fixed_values = make_slice_grid(
            model, dimension=a, reference=reference, fixed_features=fixed_features
        )[0]
    cats = {i % d for i in getattr(model, "cat_dims", ())}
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
    points = fixed_values.expand(resolution**2, d).clone()
    points[:, a], points[:, b] = xx.flatten(), yy.flatten()
    values = _evaluate(
        acq_func, _batches(points, companions), chunk_size=chunk_size, enable_grad=enable_grad
    )
    if point_mode not in ("slice", "projection", "near_slice"):
        raise ValueError("Unknown point_mode.")
    if not 0 <= slice_atol < float("inf"):
        raise ValueError("Invalid slice_atol.")
    overlays = []
    observed = getattr(model, "raw_train_X", None) if show_observations else None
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
            overlays.append(
                PlotSeries(
                    name, _vector(coordinates[:, a]), _vector(coordinates[:, b]), kind="scatter"
                )
            )
    return FieldPlotData(
        _vector(x),
        _vector(y),
        tuple(_vector(row) for row in values.reshape(resolution, resolution)),
        _slice_title(acq_func, points, dimensions, companions),
        f"x{a}",
        f"x{b}",
        "Acquisition value",
        tuple(overlays),
    )


def plot_acquisition_surface(acq_func=None, bounds=None, *, study=None, data=None, **kwargs):
    """Render a native acquisition field as heatmap, contour or surface."""
    if study is not None:
        names, axis = study_axes(study, acq_func, None, data, kwargs)
        dims = tuple(axis(i) for i in kwargs.get("dimensions", (0, 1)))
        if len(dims) != 2 or len(set(dims)) != 2:
            raise ValueError("Choose two distinct Study dimensions.")
        kwargs["dimensions"] = dims
        kwargs["fixed_features"] = map_axes(kwargs.get("fixed_features"), axis)
        if kwargs.get("fixed_values") is None and kwargs.get("reference") is None:
            kwargs["reference"] = "median"
        with torch.random.fork_rng(devices=[]):
            acq_func = study.acquisition
            if bounds is None:
                raw = acq_func.model.raw_train_X
                bounds = raw.new_tensor(list(study.search_space.bounds.values())).T
            return _draw_acquisition_surface(acq_func, bounds, data, kwargs, names)
    return _draw_acquisition_surface(acq_func, bounds, data, kwargs, None)


def _draw_acquisition_surface(acq_func, bounds, data, kwargs, names):
    preparation = {}
    for key in (
        "dimensions",
        "fixed_values",
        "fixed_features",
        "reference",
        "resolution",
        "candidates",
        "show_observations",
        "point_mode",
        "slice_atol",
        "companions",
        "chunk_size",
        "enable_grad",
    ):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if acq_func is None:
            raise ValueError("Provide acq_func or prepared data.")
        data = prepare_acquisition_surface_data(acq_func, bounds, **preparation)
    elif acq_func is not None or bounds is not None or preparation:
        raise ValueError("Prepared data cannot be combined with acquisition inputs.")
    if names is not None:
        a, b = preparation["dimensions"]
        data = replace(data, xlabel=names[a], ylabel=names[b])
    return render_field(data, **kwargs)


def prepare_candidate_data(
    candidates: Tensor, *, observations=None, pending=None, dimensions=(0, 1)
):
    """Project candidate, observation and pending input coordinates onto two axes.

    Unlike an acquisition slice, this is explicitly a projection; omitted
    coordinates are not filtered or assumed equal.
    """
    a, b = dimensions
    _inputs(candidates, a)
    _inputs(candidates, b)
    if a == b:
        raise ValueError("Choose two distinct dimensions.")
    series = []
    for name, points in (
        ("Observations", observations),
        ("Pending", pending),
        ("Candidates", candidates),
    ):
        if points is None:
            continue
        _inputs(points, a)
        if points.shape[-1] != candidates.shape[-1]:
            raise ValueError("All groups must have matching input dimensionality.")
        series.append(
            PlotSeries(name, _vector(points[:, a]), _vector(points[:, b]), kind="scatter")
        )
    return PlotData(tuple(series), "Candidate projection", f"x{a}", f"x{b}")


def plot_candidates(
    candidates=None, *, study=None, data=None, observations=None, pending=None, **kwargs
):
    """Render input-space candidates, observations and pending points."""
    dimensions = kwargs.pop("dimensions", None)
    if study is not None:
        names, axis = study_axes(study, None, None, data, kwargs)
        dims = tuple(axis(i) for i in ((0, 1) if dimensions is None else dimensions))
        if len(dims) != 2 or len(set(dims)) != 2:
            raise ValueError("Choose two distinct Study dimensions.")
        if observations is not None or pending is not None:
            raise ValueError("Study supplies observations and pending points.")
        from robotorchan.study.trial import TrialState

        def coordinates(states):
            rows = [
                [trial.params[name] for name in names]
                for trial in study.trials
                if trial.state in states
            ]
            return torch.tensor(rows, dtype=torch.double) if rows else None

        observations = coordinates((TrialState.COMPLETE,))
        pending = coordinates((TrialState.WAITING, TrialState.RUNNING))
        groups = [
            ("Observations", observations),
            ("Pending", pending),
            ("Candidates", candidates),
        ]
        series = []
        for label, points in groups:
            if points is None:
                continue
            _inputs(points, max(dims))
            if points.shape[-1] != len(names):
                raise ValueError("Points must match Study dimensionality.")
            series.append(
                PlotSeries(
                    label,
                    _vector(points[:, dims[0]]),
                    _vector(points[:, dims[1]]),
                    kind="scatter",
                )
            )
        if not series:
            raise ValueError("Study has no points to display.")
        data = PlotData(tuple(series), "Candidate projection", names[dims[0]], names[dims[1]])
        return render_plot(data, **kwargs)
    if data is None:
        if candidates is None:
            raise ValueError("Provide candidates or prepared data.")
        data = prepare_candidate_data(
            candidates,
            observations=observations,
            pending=pending,
            dimensions=(0, 1) if dimensions is None else dimensions,
        )
    elif any(v is not None for v in (candidates, observations, pending, dimensions)):
        raise ValueError("Prepared data cannot be combined with candidate inputs.")
    return render_plot(data, **kwargs)
