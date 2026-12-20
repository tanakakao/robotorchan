"""Cost and output-specific evaluation diagnostics without imputing observations."""

from __future__ import annotations

import torch
from torch import Tensor

from robotorchan.study.trial import TrialState
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._gp import _vector
from robotorchan.visualization._history import _axis, _direction, _feasible, _values
from robotorchan.visualization._render import render_plot


def prepare_cost_history_data(costs: Tensor, *, predicted_costs=None, evaluations=None):
    """Compare cumulative realized and supplied predicted evaluation costs."""
    costs = _values(costs)
    if (costs < 0).any():
        raise ValueError("Actual costs must be nonnegative.")
    axis = _axis(len(costs), evaluations)
    series = [PlotSeries("Actual cost", axis, _vector(costs.cumsum(0)))]
    if predicted_costs is not None:
        predicted = _values(predicted_costs)
        if predicted.shape != costs.shape or (predicted < 0).any():
            raise ValueError("Predicted costs must be aligned and nonnegative.")
        series.append(PlotSeries("Predicted cost", axis, _vector(predicted.cumsum(0))))
    return PlotData(tuple(series), "Cumulative evaluation cost", "Evaluation", "Cost")


def plot_cost_history(costs=None, *, data=None, **kwargs):
    """Render actual and optionally predicted cost histories."""
    preparation = {}
    for key in ("predicted_costs", "evaluations"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if costs is None:
            raise ValueError("Provide costs or prepared data.")
        data = prepare_cost_history_data(costs, **preparation)
    elif costs is not None or preparation:
        raise ValueError("Prepared data cannot be combined with costs.")
    return render_plot(data, **kwargs)


def prepare_cost_performance_data(values: Tensor, costs: Tensor, *, direction, feasible=None):
    """Show best feasible objective versus cumulative realized cost.

    Zero-cost evaluations may share a cumulative-cost coordinate.
    Before the first feasible observation, the incumbent is undefined.
    """
    values, costs = _values(values), _values(costs)
    if costs.shape != values.shape or (costs < 0).any():
        raise ValueError("Costs must be aligned and nonnegative.")
    sign = _direction(direction)
    mask = _feasible(values, feasible)
    if not mask.any():
        raise ValueError("No feasible observations are available.")
    start = int(mask.nonzero()[0, 0])
    best = (values * sign).masked_fill(~mask, -torch.inf).cummax(0).values * sign
    axis = _vector(costs.cumsum(0)[start:])
    return PlotData(
        (PlotSeries("Best feasible", axis, _vector(best[start:])),),
        "Cost-aware performance",
        "Cumulative actual cost",
        "Objective",
    )


def plot_cost_performance(values=None, costs=None, *, data=None, **kwargs):
    """Render best feasible performance by actual cumulative cost."""
    preparation = {}
    for key in ("direction", "feasible"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if values is None or costs is None:
            raise ValueError("Provide values and costs, or prepared data.")
        data = prepare_cost_performance_data(values, costs, **preparation)
    elif values is not None or costs is not None or preparation:
        raise ValueError("Prepared data cannot be combined with performance inputs.")
    return render_plot(data, **kwargs)


def prepare_budget_data(budgets, *, evaluations=None):
    """Read explicit CostBudget snapshots using their public accounting properties."""
    budgets = tuple(budgets)
    if not budgets:
        raise ValueError("Provide at least one budget snapshot.")
    axis = _axis(len(budgets), evaluations)
    series = tuple(
        PlotSeries(
            label,
            axis,
            tuple(float(getattr(budget, attr)) for budget in budgets),
            kind="scatter" if len(budgets) == 1 else "line",
        )
        for label, attr in (
            ("Spent", "spent"),
            ("Reserved", "reserved"),
            ("Remaining", "remaining"),
            ("Total", "total"),
        )
    )
    return PlotData(series, "Evaluation budget", "Checkpoint", "Cost")


def plot_budget(budgets=None, *, data=None, evaluations=None, **kwargs):
    """Render separate spent, reserved and remaining budget histories."""
    if data is None:
        if budgets is None:
            raise ValueError("Provide budget snapshots or prepared data.")
        data = prepare_budget_data(budgets, evaluations=evaluations)
    elif budgets is not None or evaluations is not None:
        raise ValueError("Prepared data cannot be combined with budget inputs.")
    return render_plot(data, **kwargs)


def prepare_decoupled_mask_data(
    selected: Tensor,
    observed: Tensor,
    *,
    evaluations=None,
    failed=None,
):
    """Represent unselected, selected unresolved, observed and failed output states.

    Status codes are 0=unselected, 1=unresolved, 2=observed, 3=failed.
    These codes are not observed objective values.
    """
    if selected.ndim != 2 or not selected.numel() or selected.dtype != torch.bool:
        raise ValueError("Expected a nonempty boolean selection matrix.")
    if observed.shape != selected.shape or observed.dtype != torch.bool:
        raise ValueError("Observed mask must align with the selection mask.")
    observed = observed.to(selected.device)
    if (observed & ~selected).any():
        raise ValueError("Observations must be selected.")
    if failed is None:
        failed = torch.zeros_like(selected)
    if failed.shape != selected.shape or failed.dtype != torch.bool:
        raise ValueError("Failed mask must align with selection.")
    failed = failed.to(selected.device)
    if (failed & (~selected | observed)).any():
        raise ValueError("Failed outputs must be selected and unobserved.")
    status = selected.to(torch.long) + observed.to(torch.long)
    status[failed] = 3
    axis = _axis(len(selected), evaluations)
    outputs = tuple(float(i) for i in range(selected.shape[-1]))
    return FieldPlotData(
        axis,
        outputs,
        tuple(_vector(row) for row in status.T),
        "Decoupled evaluation status",
        "Evaluation",
        "Output index",
        "0 unselected / 1 unresolved / 2 observed / 3 failed",
    )


def prepare_decoupled_study_data(study):
    """Adapt public trial snapshots in registration order, including partial results."""
    outputs = tuple(study.output_names)
    if not outputs:
        raise ValueError("Expected a decoupled Study with named outputs.")
    trials = sorted(study.trials, key=lambda trial: trial.number)
    if not trials:
        raise ValueError("No trials are available.")
    selected = torch.tensor([[name in t.evaluation_mask for name in outputs] for t in trials])
    observed = torch.tensor([[name in t.observations for name in outputs] for t in trials])
    failed = torch.tensor([t.state == TrialState.FAIL for t in trials])[:, None]
    return prepare_decoupled_mask_data(
        selected,
        observed,
        evaluations=[t.number for t in trials],
        failed=failed & selected & ~observed,
    )


def plot_decoupled_mask(selected=None, observed=None, *, study=None, data=None, **kwargs):
    """Render a decoupled status matrix; never interpolate discrete statuses."""
    preparation = {}
    for key in ("evaluations", "failed"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if study is not None:
            if selected is not None or observed is not None or preparation:
                raise ValueError("Study cannot be combined with raw masks.")
            data = prepare_decoupled_study_data(study)
        else:
            if selected is None or observed is None:
                raise ValueError("Provide both masks, study or prepared data.")
            data = prepare_decoupled_mask_data(selected, observed, **preparation)
    elif any(v is not None for v in (selected, observed, study)) or preparation:
        raise ValueError("Prepared data cannot be combined with evaluation inputs.")
    kind = kwargs.pop("kind", "heatmap")
    if kind != "heatmap":
        raise ValueError("Decoupled status requires a heatmap.")
    return render_field(data, kind=kind, **kwargs)


def prepare_decoupled_observations_data(
    values: Tensor,
    observed: Tensor,
    *,
    evaluations=None,
    output_names=None,
):
    """Show only actually observed outcomes, separately for each output."""
    if values.ndim != 2 or not values.numel() or not values.is_floating_point():
        raise ValueError("Expected nonempty floating-point outcome matrix.")
    if observed.shape != values.shape or observed.dtype != torch.bool:
        raise ValueError("Observed mask must align with outcomes.")
    observed = observed.to(values.device)
    if not torch.isfinite(values[observed]).all():
        raise ValueError("Observed outcomes must be finite.")
    names = (
        tuple(f"Output {i}" for i in range(values.shape[-1]))
        if output_names is None
        else tuple(output_names)
    )
    if len(names) != values.shape[-1] or len(set(names)) != len(names):
        raise ValueError("Provide distinct names for every output.")
    axis = values.new_tensor(_axis(len(values), evaluations))
    series = []
    for i, name in enumerate(names):
        mask = observed[:, i]
        if mask.any():
            series.append(
                PlotSeries(name, _vector(axis[mask]), _vector(values[mask, i]), kind="scatter")
            )
    if not series:
        raise ValueError("No observed outcomes are available.")
    return PlotData(tuple(series), "Decoupled observations", "Evaluation", "Observed value")


def plot_decoupled_observations(values=None, observed=None, *, data=None, **kwargs):
    """Render output-specific observations without imputing missing values."""
    preparation = {}
    for key in ("evaluations", "output_names"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if values is None or observed is None:
            raise ValueError("Provide values and observed mask, or prepared data.")
        data = prepare_decoupled_observations_data(values, observed, **preparation)
    elif values is not None or observed is not None or preparation:
        raise ValueError("Prepared data cannot be combined with observation inputs.")
    return render_plot(data, **kwargs)
