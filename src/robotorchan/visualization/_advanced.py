"""Fidelity, safety, preference and transfer diagnostics for native BO models."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from robotorchan.semantics.safety_bounds import safety_confidence_bounds
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._feasibility import _field, _grid
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._gp import _inputs, _ordered, _vector, make_slice_grid
from robotorchan.visualization._history import _axis
from robotorchan.visualization._render import render_plot
from robotorchan.visualization._space import _point_scores
from robotorchan.visualization._study import objective_scale, resolve_slice, study_axes


def prepare_fidelity_data(
    model,
    X: Tensor,
    fidelities,
    *,
    fidelity_dim,
    dimension=0,
    output_index=None,
    statistic="mean",
):
    """Compare native posterior slices at explicitly chosen fidelity levels.

    X uses original model coordinates, including the fidelity column. Only
    that column is replaced; all other omitted coordinates must be fixed.
    Fidelity values must be legal for the supplied model.
    """
    X = _ordered(X, dimension)
    if not 0 <= fidelity_dim < X.shape[-1] or fidelity_dim == dimension:
        raise ValueError("Choose a fidelity dimension distinct from the plotted coordinate.")
    levels = torch.as_tensor(fidelities, dtype=X.dtype, device=X.device)
    if levels.ndim != 1 or not levels.numel() or not torch.isfinite(levels).all():
        raise ValueError("Fidelities must be a finite nonempty vector.")
    if len(levels.unique()) != len(levels):
        raise ValueError("Fidelities must be distinct.")
    axis = _vector(X[:, dimension])
    series = []
    for level in levels:
        points = X.clone()
        points[:, fidelity_dim] = level
        values = _point_scores(model, points, output_index, statistic)
        series.append(PlotSeries(f"Fidelity {float(level):.17g}", axis, _vector(values)))
    return PlotData(tuple(series), "Fidelity comparison", f"x{dimension}", f"Posterior {statistic}")


def plot_fidelity(model=None, X=None, fidelities=None, *, study=None, data=None, **kwargs):
    """Render posterior comparisons at explicit fidelity levels."""
    if study is not None:
        names, axis = study_axes(study, model, X, data, kwargs)
        fidelity_dim = axis(kwargs.pop("fidelity_dim"))
        names, _ = resolve_slice(study, model, X, data, None, kwargs)
        dimension = kwargs.pop("dimension")
        if fidelity_dim == dimension:
            raise ValueError("Choose distinct fidelity and plotted dimensions.")
        if fidelities is None:
            raise ValueError("Provide explicit fidelity levels.")
        lo, hi = study.search_space.bounds[names[fidelity_dim]]
        if any(not lo <= level <= hi for level in fidelities):
            raise ValueError("Fidelity levels must lie within Study bounds.")
        grid = {
            key: kwargs.pop(key)
            for key in ("x_range", "step", "resolution", "fixed_features", "reference")
            if key in kwargs
        }
        statistic = kwargs.pop("statistic", "mean")
        output_index = kwargs.pop("output_index", None)
        with torch.random.fork_rng(devices=[]):
            model = study.model
            X = make_slice_grid(model, dimension=dimension, output_index=output_index, **grid)
            data = prepare_fidelity_data(
                model,
                X,
                fidelities,
                fidelity_dim=fidelity_dim,
                dimension=dimension,
                output_index=output_index,
                statistic=statistic,
            )
        if statistic == "mean":
            data = objective_scale(data, study, names, dimension)
        else:
            data = replace(data, xlabel=names[dimension])
        return render_plot(data, **kwargs)
    preparation = {}
    for key in ("fidelity_dim", "dimension", "output_index", "statistic"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if any(v is None for v in (model, X, fidelities)):
            raise ValueError("Provide model, X and fidelities, or prepared data.")
        data = prepare_fidelity_data(model, X, fidelities, **preparation)
    elif any(v is not None for v in (model, X, fidelities)) or preparation:
        raise ValueError("Prepared data cannot be combined with fidelity inputs.")
    return render_plot(data, **kwargs)


@torch.no_grad()
def prepare_safety_data(
    model,
    bounds: Tensor,
    constraints,
    *,
    beta=4.0,
    tolerance=0.0,
    dimensions=(0, 1),
    fixed_features=None,
    variable_space=None,
    resolution=50,
    constraint_index=None,
):
    """Evaluate the native posterior safety screen, not a physical guarantee.

    By default plot the joint accepted mask. An explicit constraint_index
    selects its signed confidence margin in its original output units.
    """
    if getattr(model, "training", False):
        raise ValueError("Call model.eval() before visualization.")
    constraints = tuple(constraints)
    _, x, y, points = _grid(bounds, dimensions, fixed_features, variable_space, resolution)
    chunks = []
    for part in points.split(512):
        margins, accepted = safety_confidence_bounds(
            model, part.unsqueeze(-2), constraints, beta=beta, tolerance=tolerance
        )
        if margins.shape != (len(part), 1, len(constraints)):
            raise ValueError("Expected unbatched pointwise safety margins.")
        if constraint_index is None:
            values = accepted[:, 0].to(bounds)
        else:
            if not 0 <= constraint_index < len(constraints):
                raise ValueError("Invalid constraint_index.")
            values = margins[:, 0, constraint_index]
        chunks.append(values)
    label = "Posterior accepted (1=yes)" if constraint_index is None else "Confidence margin"
    title = f"Posterior safety screen (beta={beta:g}, tolerance={tolerance:g})"
    return _field(x, y, torch.cat(chunks), dimensions, title, label, fixed_features)


def plot_safety(model=None, bounds=None, constraints=None, *, data=None, **kwargs):
    """Render posterior safety screening or a specific confidence margin."""
    preparation = {}
    for key in (
        "beta",
        "tolerance",
        "dimensions",
        "fixed_features",
        "variable_space",
        "resolution",
        "constraint_index",
    ):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if any(v is None for v in (model, bounds, constraints)):
            raise ValueError("Provide model, bounds and constraints, or prepared data.")
        data = prepare_safety_data(model, bounds, constraints, **preparation)
    elif any(v is not None for v in (model, bounds, constraints)) or preparation:
        raise ValueError("Prepared data cannot be combined with safety inputs.")
    kind = kwargs.pop("kind", "heatmap")
    if data.zlabel == "Posterior accepted (1=yes)" and kind != "heatmap":
        raise ValueError("Binary safety screening requires a heatmap.")
    return render_field(data, kind=kind, **kwargs)


def prepare_preference_comparisons_data(
    datapoints: Tensor, comparisons: Tensor, *, dimensions=(0, 1)
):
    """Show observed winner and loser endpoints in two original input coordinates.

    Each pair is ordered winner, loser. A separate line retains each observed
    comparison; endpoint series distinguish the direction of the preference.
    """
    a, b = dimensions
    _inputs(datapoints, a)
    _inputs(datapoints, b)
    if a == b:
        raise ValueError("Choose distinct dimensions.")
    if comparisons.ndim != 2 or comparisons.shape[-1] != 2 or not len(comparisons):
        raise ValueError("Comparisons must be a nonempty n by 2 tensor.")
    if comparisons.dtype not in (torch.int32, torch.int64):
        raise ValueError("Comparisons must contain integer indices.")
    if ((comparisons < 0) | (comparisons >= len(datapoints))).any():
        raise ValueError("Comparison index is outside datapoints.")
    if (comparisons[:, 0] == comparisons[:, 1]).any():
        raise ValueError("A comparison must contain distinct alternatives.")
    if len(comparisons) > 256:
        raise ValueError("Display at most 256 comparisons at once.")
    pairs = datapoints[comparisons.to(device=datapoints.device, dtype=torch.long)]
    series = []
    for i, pair in enumerate(pairs):
        series.append(PlotSeries(f"Pair {i}", _vector(pair[:, a]), _vector(pair[:, b])))
    for name, index in (("Winner", 0), ("Loser", 1)):
        series.append(
            PlotSeries(
                name, _vector(pairs[:, index, a]), _vector(pairs[:, index, b]), kind="scatter"
            )
        )
    return PlotData(tuple(series), "Observed preference comparisons", f"x{a}", f"x{b}")


def plot_preference_comparisons(datapoints=None, comparisons=None, *, data=None, **kwargs):
    """Render raw pairwise preference observations or prepared data."""
    preparation = {}
    if "dimensions" in kwargs:
        preparation["dimensions"] = kwargs.pop("dimensions")
    if data is None:
        if datapoints is None or comparisons is None:
            raise ValueError("Provide datapoints and comparisons, or prepared data.")
        data = prepare_preference_comparisons_data(datapoints, comparisons, **preparation)
    elif datapoints is not None or comparisons is not None or preparation:
        raise ValueError("Prepared data cannot be combined with preference inputs.")
    return render_plot(data, **kwargs)


def prepare_preference_probability_data(probabilities: Tensor):
    """Display supplied pairwise probabilities P(row preferred to column).

    No independence, symmetry or likelihood model is imposed on the supplied
    matrix; it is not inferred from differences of marginal posterior means.
    """
    if probabilities.ndim != 2 or probabilities.shape[0] != probabilities.shape[1]:
        raise ValueError("Expected a square pairwise probability matrix.")
    if not len(probabilities) or not probabilities.is_floating_point():
        raise ValueError("Expected nonempty floating-point probabilities.")
    if not torch.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must lie in [0, 1].")
    axis = tuple(float(i) for i in range(len(probabilities)))
    return FieldPlotData(
        axis,
        axis,
        tuple(_vector(row) for row in probabilities),
        "Pairwise preference probability",
        "Compared alternative",
        "Preferred alternative",
        "Probability",
    )


def plot_preference_probability(probabilities=None, *, data=None, **kwargs):
    """Render a supplied pairwise preference probability matrix."""
    if data is None:
        if probabilities is None:
            raise ValueError("Provide probabilities or prepared data.")
        data = prepare_preference_probability_data(probabilities)
    elif probabilities is not None:
        raise ValueError("Prepared data cannot be combined with probabilities.")
    kind = kwargs.pop("kind", "heatmap")
    if kind != "heatmap":
        raise ValueError("Pairwise probabilities require a heatmap.")
    return render_field(data, kind=kind, **kwargs)


def prepare_transfer_weights_data(weights: Tensor, *, evaluations=None, model_names=None):
    """Plot normalized source and target model weights, not inferred causal relevance."""
    if weights.ndim == 1:
        weights = weights.unsqueeze(0)
    if weights.ndim != 2 or not weights.numel() or not weights.is_floating_point():
        raise ValueError("Weights must be a nonempty model vector or checkpoint matrix.")
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be finite and nonnegative.")
    if not torch.allclose(weights.sum(-1), weights.new_ones(len(weights))):
        raise ValueError("Weights must sum to one at every checkpoint.")
    names = (
        (*(f"Source {i}" for i in range(weights.shape[-1] - 1)), "Target")
        if model_names is None
        else tuple(model_names)
    )
    if len(names) != weights.shape[-1]:
        raise ValueError("Specify one name per model.")
    axis = _axis(len(weights), evaluations)
    kind = "scatter" if len(weights) == 1 else "line"
    series = tuple(
        PlotSeries(name, axis, _vector(weights[:, i]), kind=kind) for i, name in enumerate(names)
    )
    return PlotData(series, "Transfer model weights", "Checkpoint", "Weight")


def plot_transfer_weights(weights=None, *, model=None, data=None, **kwargs):
    """Render explicit weights or read the public weights of a fitted RGPE model."""
    preparation = {}
    for key in ("evaluations", "model_names"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if model is not None:
            if weights is not None:
                raise ValueError("Provide weights or model, not both.")
            weights = model.weights
        if weights is None:
            raise ValueError("Provide weights, model or prepared data.")
        data = prepare_transfer_weights_data(weights, **preparation)
    elif weights is not None or model is not None or preparation:
        raise ValueError("Prepared data cannot be combined with weights.")
    return render_plot(data, **kwargs)
