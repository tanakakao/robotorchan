"""Optimization histories using explicit objective direction and evaluation order."""

from __future__ import annotations

from itertools import pairwise
from math import isfinite

import torch
from torch import Tensor

from robotorchan.study.trial import TrialState
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._render import render_plot


def _direction(direction):
    if direction not in ("maximize", "minimize"):
        raise ValueError("direction must be maximize or minimize.")
    return 1 if direction == "maximize" else -1


def _axis(n, evaluations):
    if evaluations is None:
        return tuple(float(i) for i in range(1, n + 1))
    axis = tuple(float(v) for v in evaluations)
    if len(axis) != n or not all(isfinite(v) for v in axis):
        raise ValueError("Evaluation coordinates must be finite and aligned.")
    if any(a >= b for a, b in pairwise(axis)):
        raise ValueError("Evaluation coordinates must increase strictly.")
    return axis


def _values(values):
    values = torch.as_tensor(values)
    if values.ndim != 1 or not values.numel() or not torch.isfinite(values).all():
        raise ValueError("Expected nonempty finite scalar objective values.")
    return values.to(torch.float64) if not values.is_floating_point() else values


def _feasible(values, feasible):
    if feasible is None:
        return torch.ones(len(values), device=values.device, dtype=torch.bool)
    feasible = torch.as_tensor(feasible, device=values.device)
    if feasible.shape != (len(values),) or feasible.dtype != torch.bool:
        raise ValueError("feasible must be an aligned boolean vector.")
    return feasible


def prepare_optimization_history_data(
    values: Tensor,
    *,
    direction,
    evaluations=None,
    feasible=None,
):
    """Plot observed values and running best feasible objective.

    Before the first feasible evaluation the running best is undefined and
    omitted. Evaluation order is the supplied order, not arrival time.
    """
    values = _values(values)
    sign = _direction(direction)
    axis = _axis(len(values), evaluations)
    mask = _feasible(values, feasible)
    series = []
    for name, selected in (("Observed", mask), ("Infeasible", ~mask)):
        if selected.any():
            indices = selected.nonzero(as_tuple=True)[0].tolist()
            series.append(
                PlotSeries(
                    name,
                    tuple(axis[i] for i in indices),
                    _vector(values[selected]),
                    kind="scatter",
                )
            )
    if mask.any():
        start = int(mask.nonzero()[0, 0])
        best = (sign * values).masked_fill(~mask, -torch.inf).cummax(0).values
        series.append(PlotSeries("Best feasible", axis[start:], _vector(sign * best[start:])))
    return PlotData(tuple(series), f"Optimization history ({direction})", "Evaluation", "Objective")


def _completed_scalar_trials(study):
    if getattr(study, "output_names", ()):
        raise ValueError("Decoupled Study requires explicit aligned objective values.")
    trials = sorted(study.trials, key=lambda trial: trial.number)
    completed = [
        trial
        for trial in trials
        if trial.state == TrialState.COMPLETE and trial.value is not None and isfinite(trial.value)
    ]
    if not completed:
        raise ValueError("No completed scalar trials are available.")
    if any(trial.evaluation_time is not None for trial in completed):
        raise ValueError("Timed trials require an explicit evaluation or availability ordering.")
    return completed


def _batch_observations(study):
    completed = _completed_scalar_trials(study)
    if any(trial.batch_id is None for trial in completed):
        raise ValueError("Batch history requires explicit batch metadata for completed trials.")
    groups = {}
    for trial in completed:
        groups.setdefault(trial.batch_id, []).append(trial.value)
    return sorted(groups.items())


def _batch_history(study, direction, show_mean):
    groups = _batch_observations(study)
    sign = _direction(direction)
    axis = tuple(float(batch) for batch, _ in groups)
    best = torch.tensor(
        [max(sign * value for value in values) for _, values in groups],
        dtype=torch.double,
    )
    series = [
        PlotSeries(
            "Observed",
            tuple(float(batch) for batch, values in groups for _ in values),
            tuple(value for _, values in groups for value in values),
            kind="scatter",
        ),
        PlotSeries("Best feasible", axis, _vector(sign * best.cummax(0).values)),
    ]
    if show_mean:
        series.append(PlotSeries("Batch mean", axis, tuple(sum(v) / len(v) for _, v in groups)))
    return PlotData(
        tuple(series), f"Optimization history ({direction})", "Batch number", "Objective"
    )


def prepare_study_history_data(study, *, direction=None, group_by="trial", show_mean=False):
    """Use public completed scalar trial snapshots, retaining trial or batch numbers."""
    direction = study.direction if direction is None else direction
    if group_by == "batch":
        return _batch_history(study, direction, show_mean)
    if group_by != "trial" or show_mean:
        raise ValueError("Choose trial or batch grouping; batch mean requires batch grouping.")
    completed = _completed_scalar_trials(study)
    values = torch.tensor([trial.value for trial in completed], dtype=torch.double)
    data = prepare_optimization_history_data(
        values,
        direction=study.direction if direction is None else direction,
        evaluations=[trial.number for trial in completed],
    )
    return PlotData(data.series, data.title, "Trial number", data.ylabel)


def plot_optimization_history(
    values=None,
    *,
    study=None,
    direction=None,
    evaluations=None,
    feasible=None,
    data=None,
    group_by="trial",
    show_mean=False,
    **kwargs,
):
    """Render raw values, public Study history or previously prepared data."""
    if study is None and (group_by != "trial" or show_mean):
        raise ValueError("Batch grouping requires a Study.")
    if data is None:
        if study is not None:
            if any(v is not None for v in (values, evaluations, feasible)):
                raise ValueError("Study cannot be combined with raw observations.")
            data = prepare_study_history_data(
                study, direction=direction, group_by=group_by, show_mean=show_mean
            )
        else:
            if values is None:
                raise ValueError("Provide values, study or prepared data.")
            data = prepare_optimization_history_data(
                values, direction=direction, evaluations=evaluations, feasible=feasible
            )
    elif any(v is not None for v in (values, study, direction, evaluations, feasible)):
        raise ValueError("Prepared data cannot be combined with history inputs.")
    return render_plot(data, **kwargs)


def prepare_regret_data(
    values: Tensor,
    *,
    optimum: float,
    direction,
    evaluations=None,
    feasible=None,
    kind="simple",
):
    """Compute simple or cumulative regret against an explicitly known optimum.

    Simple regret omits the undefined pre-feasibility prefix. Cumulative
    regret requires every evaluation to be feasible; no penalty is invented.
    """
    values = _values(values)
    sign = _direction(direction)
    axis = _axis(len(values), evaluations)
    mask = _feasible(values, feasible)
    if not isfinite(optimum):
        raise ValueError("A finite known optimum is required.")
    gap = sign * (optimum - values)
    if (gap[mask] < 0).any():
        raise ValueError("A feasible observation exceeds the supplied optimum.")
    if kind == "simple":
        if not mask.any():
            raise ValueError("Simple regret is undefined without a feasible observation.")
        start = int(mask.nonzero()[0, 0])
        regret = gap.masked_fill(~mask, torch.inf).cummin(0).values[start:]
        axis = axis[start:]
    elif kind == "cumulative":
        if not mask.all():
            raise ValueError("Cumulative regret requires feasible values at every evaluation.")
        regret = gap.cumsum(0)
    else:
        raise ValueError("kind must be simple or cumulative.")
    label = f"{kind.capitalize()} regret"
    return PlotData((PlotSeries(label, axis, _vector(regret)),), label, "Evaluation", label)


def plot_regret(values=None, *, study=None, data=None, **kwargs):
    """Render regret against a known optimum, using raw or Study objective values."""
    group_by = kwargs.pop("group_by", "trial")
    if group_by not in ("trial", "batch") or (group_by == "batch" and study is None):
        raise ValueError("Batch grouping requires a Study.")
    preparation = {}
    for key in ("optimum", "direction", "evaluations", "feasible", "kind"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if study is not None:
        if values is not None or data is not None or "evaluations" in preparation:
            raise ValueError("Study cannot be combined with values, data or evaluations.")
        if group_by == "batch":
            if "feasible" in preparation:
                raise ValueError("Batch regret does not accept an explicit feasibility mask.")
            groups = _batch_observations(study)
            preparation.setdefault("direction", study.direction)
            values = [v for _, row in groups for v in row]
            raw = prepare_regret_data(torch.tensor(values, dtype=torch.double), **preparation)
            ends = []
            count = 0
            for _, row in groups:
                count += len(row)
                ends.append(raw.series[0].y[count - 1])
            data = PlotData(
                (PlotSeries(raw.series[0].name, tuple(b for b, _ in groups), tuple(ends)),),
                raw.title,
                "Batch number",
                raw.ylabel,
            )
            return render_plot(data, **kwargs)
        completed = _completed_scalar_trials(study)
        values = torch.tensor([trial.value for trial in completed], dtype=torch.double)
        preparation.setdefault("direction", study.direction)
        preparation["evaluations"] = [trial.number for trial in completed]
        data = prepare_regret_data(values, **preparation)
        data = PlotData(data.series, data.title, "Trial number", data.ylabel)
        return render_plot(data, **kwargs)
    if data is None:
        if values is None:
            raise ValueError("Provide values or prepared data.")
        data = prepare_regret_data(values, **preparation)
    elif values is not None or preparation:
        raise ValueError("Prepared data cannot be combined with regret inputs.")
    return render_plot(data, **kwargs)


def prepare_schedule_history_data(study, *, component="acquisition"):
    """Group recorded proposal events by component, retaining trial numbers."""
    if component not in ("model", "acquisition", "optimizer", "fit", "acquisition_source"):
        raise ValueError("Unknown schedule component.")
    groups = {}
    for trial in study.trials:
        if component in trial.generation:
            groups.setdefault(trial.generation[component], []).append(trial.number)
    if not groups:
        raise ValueError("No recorded generation metadata for this component.")
    series = tuple(
        PlotSeries(name, tuple(numbers), (float(index),) * len(numbers), kind="scatter")
        for index, (name, numbers) in enumerate(groups.items())
    )
    return PlotData(series, f"Schedule history: {component}", "Trial number", "Component index")


def plot_schedule_history(*, study=None, component="acquisition", data=None, **kwargs):
    """Render recorded component selections without fitting or proposing."""
    if data is None:
        if study is None:
            raise ValueError("Provide a Study or prepared data.")
        data = prepare_schedule_history_data(study, component=component)
    elif study is not None:
        raise ValueError("Prepared data cannot be combined with a Study.")
    return render_plot(data, **kwargs)
