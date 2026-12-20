"""Dynamic BO diagnostics with distinct decision, evaluation and arrival clocks."""

from __future__ import annotations

import torch
from torch import Tensor

from robotorchan.temporal.dynamic_metrics import dynamic_regret
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._history import _axis
from robotorchan.visualization._render import render_plot


def prepare_dynamic_regret_data(outcomes: Tensor, oracle: Tensor, *, times=None, maximize=True):
    """Use the native same-time oracle regret, not a static incumbent."""
    result = dynamic_regret(outcomes, oracle, maximize=maximize)
    axis = _axis(len(outcomes), times)
    return PlotData(
        (
            PlotSeries("Instantaneous regret", axis, _vector(result.instantaneous)),
            PlotSeries("Cumulative regret", axis, _vector(result.cumulative)),
        ),
        "Dynamic regret",
        "Evaluation" if times is None else "Evaluation time",
        "Regret",
    )


def plot_dynamic_regret(outcomes=None, oracle=None, *, data=None, **kwargs):
    """Render same-time dynamic regret and its cumulative evaluation sum."""
    preparation = {}
    for key in ("times", "maximize"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if outcomes is None or oracle is None:
            raise ValueError("Provide outcomes and oracle, or prepared data.")
        data = prepare_dynamic_regret_data(outcomes, oracle, **preparation)
    elif outcomes is not None or oracle is not None or preparation:
        raise ValueError("Prepared data cannot be combined with regret inputs.")
    return render_plot(data, **kwargs)


def prepare_dynamic_history_data(result, *, statistic="training_counts", dimension=None):
    """Read a native DynamicBOResult without changing optimizer state.

    Training counts, drift and trust-region lengths use the decision clock.
    Candidates use target time and outcomes use availability time. Batch
    observations are displayed separately, with no implicit batch averaging.
    """
    decision = result.decision_times
    n = len(decision)
    decision_axis = _axis(n, decision)
    target, arrival = result.target_times, result.available_times
    if target.shape != decision.shape or arrival.shape != decision.shape:
        raise ValueError("Dynamic clocks must align with decisions.")
    if not torch.isfinite(target).all() or not torch.isfinite(arrival).all():
        raise ValueError("Dynamic clocks must be finite.")
    if (target < decision).any() or (arrival < target).any():
        raise ValueError("Expected decision <= target <= availability.")
    if statistic in ("training_counts", "drift_scores", "trust_region_lengths"):
        values = getattr(result, statistic)
        if values is None or values.shape != (n,):
            raise ValueError("Requested decision diagnostic is unavailable or misaligned.")
        return PlotData(
            (PlotSeries(statistic, decision_axis, _vector(values)),),
            "Dynamic BO diagnostics",
            "Decision time",
            statistic,
        )
    if statistic == "candidate":
        values = result.candidates
        if values.ndim != 3 or values.shape[0] != n or not values.shape[1]:
            raise ValueError("Expected candidates of shape rounds by q by d.")
        if dimension is None or not 0 <= dimension < values.shape[-1]:
            raise ValueError("Specify a valid candidate dimension.")
        values = values[..., dimension]
        times, xlabel = target, "Target time"
    elif statistic == "outcome":
        values = result.outcomes
        if values.ndim == 3 and values.shape[-1] == 1:
            values = values[..., 0]
        if values.ndim != 2 or values.shape[0] != n or not values.shape[1]:
            raise ValueError("Expected scalar outcomes of shape rounds by q.")
        times, xlabel = arrival, "Availability time"
    else:
        raise ValueError("Unknown dynamic history statistic.")
    series = tuple(
        PlotSeries(f"Batch position {i}", _vector(times), _vector(values[:, i]), kind="scatter")
        for i in range(values.shape[1])
    )
    return PlotData(series, "Dynamic BO history", xlabel, statistic)


def plot_dynamic_history(result=None, *, data=None, **kwargs):
    """Render an explicitly selected dynamic BO diagnostic."""
    preparation = {}
    for key in ("statistic", "dimension"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if result is None:
            raise ValueError("Provide a dynamic result or prepared data.")
        data = prepare_dynamic_history_data(result, **preparation)
    elif result is not None or preparation:
        raise ValueError("Prepared data cannot be combined with dynamic history inputs.")
    return render_plot(data, **kwargs)


def prepare_evaluation_timeline_data(history, *, decision_time=None):
    """Show launched output-specific evaluation and availability events.

    A cutoff hides future arrivals, even if their values exist in the archive.
    Each output has its own row; no missing output is converted to zero.
    """
    if decision_time is not None and not torch.isfinite(torch.as_tensor(decision_time)):
        raise ValueError("Decision time must be finite.")
    selected = history.mask
    if decision_time is not None:
        selected = selected & (history.start_times <= decision_time)[:, None]
        resolved = history.resolved(decision_time) & selected
    else:
        resolved = selected
    rows, outputs = torch.where(selected)
    if not len(rows):
        raise ValueError("No launched evaluations at the supplied cutoff.")
    series = [
        PlotSeries(
            "Started",
            _vector(history.start_times[rows]),
            _vector(outputs),
            kind="scatter",
        )
    ]
    completed = selected
    if decision_time is not None:
        completed = selected & (history.end_times <= decision_time)[:, None]
    rows, outputs = torch.where(completed)
    if len(rows):
        series.append(
            PlotSeries(
                "Evaluated", _vector(history.end_times[rows]), _vector(outputs), kind="scatter"
            )
        )
    rows, outputs = torch.where(resolved)
    if len(rows):
        series.append(
            PlotSeries(
                "Available",
                _vector(history.arrival_times[rows, outputs]),
                _vector(outputs),
                kind="scatter",
            )
        )
    return PlotData(tuple(series), "Output-specific evaluation timeline", "Time", "Output index")


def plot_evaluation_timeline(history=None, *, data=None, decision_time=None, **kwargs):
    """Render archived output-specific clocks, optionally as of a decision."""
    if data is None:
        if history is None:
            raise ValueError("Provide an evaluation archive or prepared data.")
        data = prepare_evaluation_timeline_data(history, decision_time=decision_time)
    elif history is not None or decision_time is not None:
        raise ValueError("Prepared data cannot be combined with timeline inputs.")
    return render_plot(data, **kwargs)
