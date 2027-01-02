"""Observed multiobjective fronts and exact dominated hypervolume histories."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from torch import Tensor

from robotorchan.study.trial import TrialState
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._history import _axis, _direction, _feasible
from robotorchan.visualization._panels import _panel_figure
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


def _study_objectives(study, values, data, directions, objective_names):
    from robotorchan.study.study import Study

    if not isinstance(study, Study):
        raise TypeError("study must be a Study.")
    if values is not None or data is not None:
        raise ValueError("Study cannot be combined with values or prepared data.")
    if directions is None:
        raise ValueError("Specify one direction per selected objective.")
    names = tuple(study.output_names if objective_names is None else objective_names)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Select at least two distinct Study outputs.")
    if not set(names).issubset(study.output_names):
        raise ValueError("Unknown Study objective output.")
    trials = [
        trial
        for trial in sorted(study.trials, key=lambda t: t.number)
        if trial.state is TrialState.COMPLETE and set(names).issubset(trial.observations)
    ]
    if not trials:
        raise ValueError("No jointly observed completed objective vectors.")
    if any(trial.evaluation_time is not None for trial in trials):
        raise ValueError("Timed Study requires explicit objective values and ordering.")
    values = torch.tensor(
        [[trial.observations[name] for name in names] for trial in trials],
        dtype=torch.double,
    )
    return values, names, [trial.number for trial in trials]


def plot_pareto_front(
    values=None, *, study=None, data=None, layout="projection", columns=2, **kwargs
):
    """Render observed points in one projection or every pair of objectives.

    Pairwise panels use full-dimensional feasible dominance, not pairwise dominance.
    """
    if layout not in ("projection", "pairwise"):
        raise ValueError("layout must be 'projection' or 'pairwise'.")
    if type(columns) is not int or columns < 1:
        raise ValueError("columns must be a positive integer.")
    if study is not None:
        values, names, _ = _study_objectives(
            study, values, data, kwargs.get("directions"), kwargs.get("objective_names")
        )
        kwargs["objective_names"] = names
        objectives = kwargs.get("objectives", "all" if layout == "pairwise" else (0, 1))
        if not isinstance(objectives, str) or objectives != "all":
            kwargs["objectives"] = tuple(
                names.index(i) if isinstance(i, str) else i for i in objectives
            )
    preparation = {}
    for key in ("directions", "objectives", "objective_names", "feasible"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if layout == "pairwise":
        if values is None or data is not None:
            raise ValueError("Pairwise layout requires objective values or Study.")
        _objectives(values, preparation["directions"])
        objectives = preparation.pop("objectives", "all")
        indices = (
            tuple(range(values.shape[1]))
            if isinstance(objectives, str) and objectives == "all"
            else tuple(objectives)
        )
        if (
            len(indices) < 2
            or any(type(i) is not int or not 0 <= i < values.shape[1] for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Select at least two distinct valid objectives.")
        pairs = tuple(combinations(indices, 2))

        def panel(pair, options):
            prepared = prepare_pareto_front_data(values, objectives=pair, **preparation)
            return render_plot(
                replace(prepared, title=f"{prepared.xlabel} / {prepared.ylabel}"), **options
            )

        return _panel_figure(pairs, panel, columns, kwargs)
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


def plot_hypervolume(values=None, *, study=None, data=None, **kwargs):
    """Render a feasible hypervolume trajectory with a fixed reference."""
    if study is not None:
        if "evaluations" in kwargs:
            raise ValueError("Study supplies trial numbers.")
        values, _, evaluations = _study_objectives(
            study, values, data, kwargs.get("directions"), kwargs.pop("objective_names", None)
        )
        kwargs["evaluations"] = evaluations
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
