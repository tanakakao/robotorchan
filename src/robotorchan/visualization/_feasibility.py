"""Constraint and trust-region diagnostics in public candidate coordinates."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from robotorchan.optim.constraints.contracts import resolve_candidate_constraints
from robotorchan.optim.constraints.evaluation import candidate_constraint_violation
from robotorchan.optim.constraints.validation import (
    validate_candidate_constraints,
    validate_mixed_constraint_dimensions,
)
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._gp import _inputs, _vector
from robotorchan.visualization._render import render_plot
from robotorchan.visualization._space import _axis_values, _fixed, _space
from robotorchan.visualization._study import map_axes, study_axes


def _grid(bounds, dimensions, fixed_features, variable_space, resolution):
    space = _space(bounds, variable_space)
    a, b = dimensions
    if a == b:
        raise ValueError("Choose distinct dimensions.")
    if a not in space.continuous_dims or b not in space.continuous_dims:
        raise ValueError("Field axes must be continuous; use mixed slices for discrete axes.")
    x = _axis_values(space, a, resolution)
    y = _axis_values(space, b, resolution)
    fixed = _fixed(space, dimensions, fixed_features)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    points = fixed.expand(len(x) * len(y), -1).clone()
    points[:, a], points[:, b] = xx.flatten(), yy.flatten()
    return space, x, y, points


def _field(x, y, values, dimensions, title, label, fixed_features):
    a, b = dimensions
    title = f"{title}, fixed={dict(fixed_features)}" if fixed_features else title
    return FieldPlotData(
        _vector(x),
        _vector(y),
        tuple(_vector(row) for row in values.reshape(len(y), len(x))),
        title,
        f"x{a}",
        f"x{b}",
        label,
    )


@torch.no_grad()
def prepare_feasibility_data(
    bounds: Tensor,
    *,
    constraints=None,
    inequality_constraints=None,
    equality_constraints=None,
    nonlinear_inequality_constraints=None,
    nonlinear_equality_constraints=None,
    nonlinear_equality_tolerance=1e-6,
    equality_tolerance=1e-6,
    dimensions=(0, 1),
    fixed_features=None,
    variable_space=None,
    resolution=50,
    statistic="feasible",
):
    """Evaluate deterministic candidate constraints on a q=1 continuous slice."""
    space, x, y, points = _grid(bounds, dimensions, fixed_features, variable_space, resolution)
    constraints = resolve_candidate_constraints(
        constraints,
        inequality_constraints=inequality_constraints,
        equality_constraints=equality_constraints,
        nonlinear_inequality_constraints=nonlinear_inequality_constraints,
        nonlinear_equality_constraints=nonlinear_equality_constraints,
        nonlinear_equality_tolerance=nonlinear_equality_tolerance,
    )
    validate_candidate_constraints(constraints, bounds=bounds, q=1)
    validate_mixed_constraint_dimensions(constraints, space)
    linear = (*constraints.inequality_constraints, *constraints.equality_constraints)
    if any(indices.ndim == 2 for indices, _, _ in linear) or any(
        not intra for _, intra in constraints.nonlinear_inequality_constraints
    ):
        raise ValueError("Inter-point constraints require explicit joint candidate batches.")
    violation = candidate_constraint_violation(
        points.unsqueeze(-2), constraints, equality_tolerance=equality_tolerance
    )
    if statistic == "feasible":
        values = (violation <= 0).to(bounds)
        label = "Feasible (1=yes)"
    elif statistic == "violation":
        values = violation
        label = "Total violation"
    else:
        raise ValueError("statistic must be feasible or violation.")
    return _field(x, y, values, dimensions, "Candidate constraints", label, fixed_features)


@torch.no_grad()
def prepare_probability_of_feasibility_data(
    probability,
    bounds: Tensor,
    *,
    dimensions=(0, 1),
    fixed_features=None,
    variable_space=None,
    resolution=50,
):
    """Plot a supplied joint or marginal feasibility probability callable.

    The callable receives n by 1 by d and returns n or n by 1 probabilities.
    No independence assumption or probability aggregation is introduced.
    """
    _, x, y, points = _grid(bounds, dimensions, fixed_features, variable_space, resolution)
    model = getattr(probability, "model", None)
    if getattr(probability, "training", False) or getattr(model, "training", False):
        raise ValueError("Call eval() before visualization.")
    chunks = []
    for part in points.split(512):
        values = probability(part.unsqueeze(-2))
        if values.shape == (len(part), 1):
            values = values[:, 0]
        if values.shape != (len(part),):
            raise ValueError("Expected one probability per candidate.")
        if not torch.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Feasibility probabilities must lie in [0, 1].")
        chunks.append(values)
    return _field(
        x,
        y,
        torch.cat(chunks),
        dimensions,
        "Probability of feasibility",
        "Probability",
        fixed_features,
    )


def _study_field(study, bounds, data, kwargs):
    names, axis = study_axes(study, bounds, None, data, kwargs)
    if "variable_space" in kwargs:
        raise ValueError("Study supplies the variable space.")
    dims = tuple(axis(i) for i in kwargs.get("dimensions", (0, 1)))
    if len(dims) != 2 or len(set(dims)) != 2:
        raise ValueError("Choose two distinct Study dimensions.")
    kwargs["dimensions"] = dims
    kwargs["fixed_features"] = map_axes(kwargs.get("fixed_features"), axis)
    space = study.variable_space
    bounds = (
        space.bounds
        if space is not None
        else torch.tensor(list(study.search_space.bounds.values()), dtype=torch.double).T
    )
    kwargs["variable_space"] = space
    return bounds, names, dims


def plot_feasibility(bounds=None, *, study=None, data=None, **kwargs):
    """Render deterministic feasibility or total violation."""
    if study is not None:
        if any(
            key in kwargs
            for key in (
                "constraints",
                "inequality_constraints",
                "equality_constraints",
                "nonlinear_inequality_constraints",
                "nonlinear_equality_constraints",
            )
        ):
            raise ValueError("Study supplies candidate constraints.")
        bounds, names, dims = _study_field(study, bounds, data, kwargs)
        kwargs["constraints"] = study.candidate_constraints
    preparation = {}
    for key in (
        "constraints",
        "inequality_constraints",
        "equality_constraints",
        "nonlinear_inequality_constraints",
        "nonlinear_equality_constraints",
        "nonlinear_equality_tolerance",
        "equality_tolerance",
        "dimensions",
        "fixed_features",
        "variable_space",
        "resolution",
        "statistic",
    ):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if bounds is None:
            raise ValueError("Provide bounds or prepared data.")
        data = prepare_feasibility_data(bounds, **preparation)
    elif bounds is not None or preparation:
        raise ValueError("Prepared data cannot be combined with constraint inputs.")
    if study is not None:
        data = replace(data, xlabel=names[dims[0]], ylabel=names[dims[1]])
    kind = kwargs.pop("kind", "heatmap")
    if data.zlabel == "Feasible (1=yes)" and kind != "heatmap":
        raise ValueError("Binary feasibility requires a heatmap.")
    return render_field(data, kind=kind, **kwargs)


def plot_probability_of_feasibility(
    probability=None, bounds=None, *, study=None, data=None, **kwargs
):
    """Render supplied predictive feasibility probabilities."""
    if study is not None:
        bounds, names, dims = _study_field(study, bounds, data, kwargs)
    preparation = {}
    for key in ("dimensions", "fixed_features", "variable_space", "resolution"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if probability is None or bounds is None:
            raise ValueError("Provide probability and bounds, or prepared data.")
        data = prepare_probability_of_feasibility_data(probability, bounds, **preparation)
    elif probability is not None or bounds is not None or preparation:
        raise ValueError("Prepared data cannot be combined with probability inputs.")
    if study is not None:
        data = replace(data, xlabel=names[dims[0]], ylabel=names[dims[1]])
    return render_field(data, **kwargs)


def prepare_trust_region_data(region_bounds: Tensor, *, dimensions=(0, 1), candidates=None):
    """Project one or more already-computed native trust-region rectangles.

    Supply bounds of shape 2 by d or r by 2 by d. Projection does not
    imply feasibility or membership in the omitted coordinates.
    """
    if region_bounds.ndim == 2:
        region_bounds = region_bounds.unsqueeze(0)
    if region_bounds.ndim != 3 or region_bounds.shape[1] != 2 or not len(region_bounds):
        raise ValueError("Expected trust-region bounds of shape r by 2 by d.")
    if not region_bounds.is_floating_point() or not torch.isfinite(region_bounds).all():
        raise ValueError("Region bounds must be finite floating-point values.")
    if (region_bounds[:, 0] > region_bounds[:, 1]).any():
        raise ValueError("Invalid trust-region bounds.")
    a, b = dimensions
    d = region_bounds.shape[-1]
    if a == b or not 0 <= a < d or not 0 <= b < d:
        raise ValueError("Choose two distinct valid dimensions.")
    series = []
    for i, (lower, upper) in enumerate(region_bounds):
        x0, x1 = float(lower[a]), float(upper[a])
        y0, y1 = float(lower[b]), float(upper[b])
        series.append(
            PlotSeries(
                f"Region {i}",
                (x0, x1, x1, x0, x0),
                (y0, y0, y1, y1, y0),
            )
        )
    if candidates is not None:
        _inputs(candidates, a)
        if candidates.shape[-1] != d:
            raise ValueError("Candidates must match region dimensionality.")
        series.append(
            PlotSeries(
                "Candidates", _vector(candidates[:, a]), _vector(candidates[:, b]), kind="scatter"
            )
        )
    return PlotData(tuple(series), "Trust-region projection", f"x{a}", f"x{b}")


def plot_trust_region(
    region_bounds=None, *, study=None, data=None, candidates=None, dimensions=None, **kwargs
):
    """Render native TuRBO bounds without changing optimizer state."""
    if study is not None:
        names, axis = study_axes(study, region_bounds, None, data, kwargs)
        dims = tuple(axis(i) for i in ((0, 1) if dimensions is None else dimensions))
        data = prepare_trust_region_data(
            study.trust_region_bounds(), dimensions=dims, candidates=candidates
        )
        data = replace(data, xlabel=names[dims[0]], ylabel=names[dims[1]])
        return render_plot(data, **kwargs)
    if data is None:
        if region_bounds is None:
            raise ValueError("Provide region_bounds or prepared data.")
        data = prepare_trust_region_data(
            region_bounds,
            candidates=candidates,
            dimensions=(0, 1) if dimensions is None else dimensions,
        )
    elif any(v is not None for v in (region_bounds, candidates, dimensions)):
        raise ValueError("Prepared data cannot be combined with region inputs.")
    return render_plot(data, **kwargs)
