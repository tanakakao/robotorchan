"""Mixed search coordinates and partial dependence without model refitting."""

from __future__ import annotations

from math import ceil, floor

import torch
from torch import Tensor

from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.visualization._acquisition import _evaluate
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _inputs, _output, _posterior, _vector
from robotorchan.visualization._render import render_plot


def _space(bounds, variable_space):
    if variable_space is None:
        return MixedVariableSpace(bounds)
    if not variable_space.matches_bounds(bounds):
        raise ValueError("variable_space must match bounds, dtype and device.")
    return variable_space


def _axis_values(space, dimension, resolution):
    if not 0 <= dimension < space.input_dim:
        raise ValueError("Invalid dimension.")
    if type(resolution) is not int or not 2 <= resolution <= 256:
        raise ValueError("resolution must be an integer between 2 and 256.")
    bounds = space.bounds
    if dimension in space.categorical_dims:
        axis = bounds.new_tensor(space.categorical_values[dimension])
    elif dimension in space.integer_dims:
        lo = ceil(float(bounds[0, dimension]))
        hi = floor(float(bounds[1, dimension]))
        if hi - lo + 1 > 256:
            raise ValueError("Integer grid exceeds 256 legal values.")
        axis = torch.arange(lo, hi + 1, dtype=bounds.dtype, device=bounds.device)
    else:
        axis = torch.linspace(
            bounds[0, dimension],
            bounds[1, dimension],
            resolution,
            dtype=bounds.dtype,
            device=bounds.device,
        )
    if len(axis) > 256 or len(torch.unique(axis)) != len(axis):
        raise ValueError("Grid requires at most 256 distinct representable coordinates.")
    return axis


def _fixed(space, dimensions, fixed_features):
    fixed = dict(fixed_features or {})
    other = set(range(space.input_dim)) - set(dimensions)
    if set(fixed) != other:
        raise ValueError("fixed_features must specify exactly the omitted dimensions.")
    space.validate_fixed_features(fixed)
    point = space.bounds[0].clone()
    for dim, value in fixed.items():
        point[dim] = value
    return point


def _point_scores(model, points, output_index, statistic):
    if statistic not in ("mean", "std", "variance"):
        raise ValueError("statistic must be mean, std or variance.")
    scores = []
    with torch.no_grad():
        for part in points.split(512):
            posterior = _posterior(model, part.unsqueeze(-2), False)
            values = posterior.mean if statistic == "mean" else posterior.variance
            if values.ndim != 3 or values.shape[:2] != (len(part), 1):
                raise ValueError("Expected one unbatched posterior per point.")
            values = _output(values[:, 0, :], len(part), output_index)
            if statistic == "std":
                values = values.clamp_min(0).sqrt()
            scores.append(values)
    return torch.cat(scores)


def prepare_mixed_slice_data(
    model,
    bounds: Tensor,
    *,
    dimension=0,
    fixed_features=None,
    variable_space=None,
    resolution=50,
    output_index=None,
    statistic="mean",
    acquisition=False,
):
    """Evaluate legal coordinates on a fixed slice; categories are never interpolated."""
    space = _space(bounds, variable_space)
    axis = _axis_values(space, dimension, resolution)
    fixed = _fixed(space, (dimension,), fixed_features)
    points = fixed.expand(len(axis), -1).clone()
    points[:, dimension] = axis
    if acquisition:
        values = _evaluate(model, points.unsqueeze(-2))
        label = "Acquisition value"
    else:
        values = _point_scores(model, points, output_index, statistic)
        label = f"Posterior {statistic}"
    kind = "line" if dimension in space.continuous_dims else "scatter"
    return PlotData(
        (PlotSeries(label, _vector(axis), _vector(values), kind=kind),),
        f"Fixed slice: x{dimension}, fixed={dict(fixed_features or {})}",
        f"x{dimension}",
        label,
    )


def plot_mixed_slice(model=None, bounds=None, *, data=None, **kwargs):
    """Render a mixed-variable posterior or acquisition slice."""
    preparation = {}
    for key in (
        "dimension",
        "fixed_features",
        "variable_space",
        "resolution",
        "output_index",
        "statistic",
        "acquisition",
    ):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if model is None or bounds is None:
            raise ValueError("Provide model and bounds, or prepared data.")
        data = prepare_mixed_slice_data(model, bounds, **preparation)
    elif model is not None or bounds is not None or preparation:
        raise ValueError("Prepared data cannot be combined with slice inputs.")
    return render_plot(data, **kwargs)


def prepare_partial_dependence_data(
    model,
    bounds: Tensor,
    reference_X: Tensor,
    *,
    dimension=0,
    variable_space=None,
    resolution=50,
    output_index=None,
    ice=False,
):
    """Average posterior means over supplied reference rows, with optional ICE.

    Replacing one feature can create unsupported combinations. This is a
    marginal model diagnostic, not a causal effect or feasible optimization.
    """
    space = _space(bounds, variable_space)
    axis = _axis_values(space, dimension, resolution)
    _inputs(reference_X, dimension)
    if reference_X.shape[-1] != space.input_dim:
        raise ValueError("Reference rows must match the input dimension.")
    if reference_X.dtype != bounds.dtype or reference_X.device != bounds.device:
        raise ValueError("Reference rows must match bounds dtype and device.")
    if ((reference_X < bounds[0]) | (reference_X > bounds[1])).any():
        raise ValueError("Reference rows must lie within bounds.")
    for dim in space.integer_dims:
        if (reference_X[:, dim] != reference_X[:, dim].round()).any():
            raise ValueError("Reference integer coordinates must be integral.")
    for dim in space.categorical_dims:
        allowed = bounds.new_tensor(space.categorical_values[dim])
        if not torch.isin(reference_X[:, dim], allowed).all():
            raise ValueError("Reference categorical coordinates must be legal.")
    if ice and len(reference_X) > 100:
        raise ValueError("ICE displays at most 100 reference rows.")
    rows = []
    for value in axis:
        points = reference_X.clone()
        points[:, dimension] = value
        rows.append(_point_scores(model, points, output_index, "mean"))
    predictions = torch.stack(rows)
    kind = "line" if dimension in space.continuous_dims else "scatter"
    series = [
        PlotSeries("Partial dependence", _vector(axis), _vector(predictions.mean(1)), kind=kind)
    ]
    if ice:
        series.extend(
            PlotSeries(f"ICE {i}", _vector(axis), _vector(row), kind=kind)
            for i, row in enumerate(predictions.T)
        )
    return PlotData(
        tuple(series),
        "Partial dependence (reference average)",
        f"x{dimension}",
        "Posterior mean",
    )


def plot_partial_dependence(model=None, bounds=None, reference_X=None, *, data=None, **kwargs):
    """Render marginal reference-averaged predictions or individual curves."""
    preparation = {}
    for key in ("dimension", "variable_space", "resolution", "output_index", "ice"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if model is None or bounds is None or reference_X is None:
            raise ValueError("Provide model, bounds and reference_X, or prepared data.")
        data = prepare_partial_dependence_data(model, bounds, reference_X, **preparation)
    elif any(v is not None for v in (model, bounds, reference_X)) or preparation:
        raise ValueError("Prepared data cannot be combined with prediction inputs.")
    return render_plot(data, **kwargs)
