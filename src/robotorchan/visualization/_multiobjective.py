"""Observed multiobjective fronts and exact dominated hypervolume histories."""

from __future__ import annotations

import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from torch import Tensor

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._history import _axis, _direction, _feasible
from robotorchan.visualization._render import render_plot


def _objectives(values, directions):
    if values.ndim != 2 or not len(values) or values.shape[-1] < 2:
        raise ValueError("Expected nonempty n by m objective values with m >= 2.")
    if not values.is_floating_point() or not torch.isfinite(values).all():
        raise ValueError("Objective values must be finite floating-point values.")
    if len(directions) != values.shape[-1]:
        raise ValueError("Specify one direction per objective.")
    signs = values.new_tensor([_direction(direction) for direction in directions])
    return values * signs, signs


def prepare_pareto_front_data(
    values: Tensor,
    *,
    directions,
    objectives=(0, 1),
    objective_names=None,
    feasible=None,
):
    """Project the full-dimensional feasible nondominated front onto two axes.

    Dominance is evaluated across every objective, not only the displayed
    pair. Coordinates are always the original objective values.
    """
    oriented, _ = _objectives(values, directions)
    a, b = objectives
    m = values.shape[-1]
    if a == b or not 0 <= a < m or not 0 <= b < m:
        raise ValueError("Choose two distinct valid objectives.")
    names = tuple(f"Objective {i}" for i in range(m))
    if objective_names is not None:
        names = tuple(objective_names)
        if len(names) != m:
            raise ValueError("Supply one name per objective.")
    mask = _feasible(values, feasible)
    front = torch.zeros_like(mask)
    if mask.any():
        front[mask] = is_non_dominated(oriented[mask], deduplicate=False)
    series = []
    for name, selected in (
        ("Dominated", mask & ~front),
        ("Infeasible", ~mask),
        ("Pareto front", front),
    ):
        if selected.any():
            series.append(
                PlotSeries(
                    name,
                    _vector(values[selected, a]),
                    _vector(values[selected, b]),
                    kind="scatter",
                )
            )
    title = "Pareto front" if m == 2 else "Full-dimensional Pareto front (projection)"
    return PlotData(tuple(series), title, names[a], names[b])


def plot_pareto_front(values=None, *, data=None, **kwargs):
    """Render observed nondominated and dominated points."""
    preparation = {}
    for key in ("directions", "objectives", "objective_names", "feasible"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if values is None:
            raise ValueError("Provide objective values or prepared data.")
        data = prepare_pareto_front_data(values, **preparation)
    elif values is not None or preparation:
        raise ValueError("Prepared data cannot be combined with objective inputs.")
    return render_plot(data, **kwargs)


@torch.no_grad()
def prepare_hypervolume_data(
    values: Tensor,
    *,
    directions,
    reference_point: Tensor,
    evaluations=None,
    feasible=None,
):
    """Compute exact feasible dominated hypervolume at every evaluation.

    The fixed reference point is supplied in original objective units.
    An empty feasible or reference-dominating set has zero hypervolume.
    Exact hypervolume can be expensive for many objectives or observations.
    """
    oriented, signs = _objectives(values, directions)
    if reference_point.shape != (values.shape[-1],):
        raise ValueError("Reference point must have one coordinate per objective.")
    if not torch.isfinite(reference_point).all():
        raise ValueError("Reference point must be finite.")
    reference = reference_point.to(values) * signs
    mask = _feasible(values, feasible) & (oriented > reference).all(-1)
    axis = _axis(len(values), evaluations)
    hv = Hypervolume(reference)
    scores = []
    previous = 0.0
    for i in range(len(values)):
        if mask[i]:
            observed = oriented[: i + 1][mask[: i + 1]]
            front = observed[is_non_dominated(observed)]
            previous = float(hv.compute(front))
        scores.append(previous)
    return PlotData(
        (PlotSeries("Hypervolume", axis, tuple(scores)),),
        "Dominated hypervolume",
        "Evaluation",
        "Hypervolume",
    )


def plot_hypervolume(values=None, *, data=None, **kwargs):
    """Render a feasible hypervolume trajectory with a fixed reference."""
    preparation = {}
    for key in ("directions", "reference_point", "evaluations", "feasible"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if values is None:
            raise ValueError("Provide objective values or prepared data.")
        data = prepare_hypervolume_data(values, **preparation)
    elif values is not None or preparation:
        raise ValueError("Prepared data cannot be combined with objective inputs.")
    return render_plot(data, **kwargs)
