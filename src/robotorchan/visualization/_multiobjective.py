"""Observed and predicted multiobjective fronts and dominated hypervolume histories."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from statistics import NormalDist

import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from torch import Tensor

from robotorchan.study.trial import TrialState
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _posterior, _vector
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


@torch.no_grad()
def _predict_pareto_values(model, X, label, interval=None):
    if not isinstance(X, Tensor) or X.ndim != 2 or not all(X.shape):
        raise ValueError(f"{label} must be a nonempty n by d tensor.")
    if not X.is_floating_point() or not torch.isfinite(X).all():
        raise ValueError(f"{label} must contain finite floating-point inputs.")
    means, errors = [], []
    for part in X.split(512):
        posterior = _posterior(model, part, False)
        mean = posterior.mean
        if mean.ndim != 2 or mean.shape[0] != len(part):
            raise ValueError("Expected an unbatched posterior with shape n by m.")
        means.append(mean)
        if interval is not None:
            if not isinstance(posterior, GPyTorchPosterior):
                raise ValueError("Candidate Gaussian intervals require a GPyTorchPosterior.")
            variance = posterior.variance
            if variance.shape != mean.shape or not torch.isfinite(variance).all():
                raise ValueError("Candidate posterior variance must be finite and match the mean.")
            z = NormalDist().inv_cdf((1 + interval) / 2)
            errors.append(z * variance.clamp_min(0).sqrt())
    return torch.cat(means), torch.cat(errors) if errors else None


def _front_masks(values, directions, feasible):
    oriented, _ = _objectives(values, directions)
    mask = _feasible(values, feasible)
    front = torch.zeros_like(mask)
    if mask.any():
        front[mask] = is_non_dominated(oriented[mask], deduplicate=False)
    return mask, front


def _pareto_payload(
    values,
    *,
    directions,
    objective_names=None,
    feasible=None,
    model=None,
    candidates=None,
    candidate_Y=None,
    prediction_X=None,
    predicted_Y=None,
    predicted_feasible=None,
    show_predicted_points=False,
    candidate_interval=None,
):
    """Prepare full-dimensional point groups once, before any axis projection."""
    if candidates is not None and candidate_Y is not None:
        raise ValueError("Specify candidates or candidate_Y, not both.")
    if prediction_X is not None and predicted_Y is not None:
        raise ValueError("Specify prediction_X or predicted_Y, not both.")
    if (candidates is not None or prediction_X is not None) and model is None:
        raise ValueError("Provide a model for candidates or prediction_X.")
    if model is not None and candidates is None and prediction_X is None:
        raise ValueError("model requires candidates or prediction_X.")
    if candidate_interval is not None:
        if not 0 < candidate_interval < 1:
            raise ValueError("candidate_interval must be between zero and one.")
        if candidates is None:
            raise ValueError("candidate_interval requires model and candidates.")
    if values is None and prediction_X is None and predicted_Y is None:
        raise ValueError("Provide observed values or a prediction pool.")
    if values is None and feasible is not None:
        raise ValueError("feasible requires observed values.")
    if (
        prediction_X is None
        and predicted_Y is None
        and (predicted_feasible is not None or show_predicted_points)
    ):
        raise ValueError("Predicted point options require a prediction pool.")
    error = None
    if candidates is not None:
        candidate_Y, error = _predict_pareto_values(
            model, candidates, "candidates", candidate_interval
        )
    if prediction_X is not None:
        predicted_Y, _ = _predict_pareto_values(model, prediction_X, "prediction_X")

    # Validate all matrices independently; never append candidates to either front.
    for matrix in (values, predicted_Y, candidate_Y):
        if matrix is not None:
            _objectives(matrix, directions)
    m = len(directions)
    names = tuple(f"Objective {i}" for i in range(m))
    if objective_names is not None:
        names = tuple(objective_names)
        if len(names) != m:
            raise ValueError("Supply one name per objective.")
    groups = []
    if values is not None:
        mask, front = _front_masks(values, directions, feasible)
        for name, selected in (
            ("Dominated", mask & ~front),
            ("Infeasible", ~mask),
            ("Pareto front", front),
        ):
            if selected.any():
                groups.append((name, values[selected], None))
    if predicted_Y is not None:
        mask, front = _front_masks(predicted_Y, directions, predicted_feasible)
        if show_predicted_points:
            for name, selected in (
                ("Predicted dominated", mask & ~front),
                ("Predicted infeasible", ~mask),
            ):
                if selected.any():
                    groups.append((name, predicted_Y[selected], None))
        if front.any():
            groups.append(("Predicted Pareto front", predicted_Y[front], None))
    if candidate_Y is not None:
        groups.append(("Candidates", candidate_Y, error))
    if not groups:
        raise ValueError("No feasible predicted points to display; enable show_predicted_points.")
    return names, groups


def _project_pareto(payload, objectives):
    names, groups = payload
    a, b = objectives
    m = len(names)
    if a == b or not 0 <= a < m or not 0 <= b < m:
        raise ValueError("Choose two distinct valid objectives.")
    series = tuple(
        PlotSeries(
            name,
            _vector(Y[:, a]),
            _vector(Y[:, b]),
            kind="scatter",
            x_error=None if error is None else _vector(error[:, a]),
            y_error=None if error is None else _vector(error[:, b]),
        )
        for name, Y, error in groups
    )
    title = "Pareto front" if m == 2 else "Full-dimensional Pareto front (projection)"
    return PlotData(series, title, names[a], names[b])


def prepare_pareto_front_data(
    values: Tensor | None = None,
    *,
    directions,
    objectives=(0, 1),
    objective_names=None,
    feasible=None,
    model=None,
    candidates=None,
    candidate_Y=None,
    prediction_X=None,
    predicted_Y=None,
    predicted_feasible=None,
    show_predicted_points=False,
    candidate_interval=None,
):
    """Project observed and independently predicted nondominated fronts.

    Candidate coordinates are model posterior means (or explicit candidate_Y),
    never members of either dominance calculation. Prediction_X defines a finite
    input pool, or predicted_Y supplies its objective values directly.
    Both fronts use all objective directions and their own feasibility masks.
    Optional Gaussian candidate intervals are marginal, not joint regions.
    """
    payload = _pareto_payload(
        values,
        directions=directions,
        objective_names=objective_names,
        feasible=feasible,
        model=model,
        candidates=candidates,
        candidate_Y=candidate_Y,
        prediction_X=prediction_X,
        predicted_Y=predicted_Y,
        predicted_feasible=predicted_feasible,
        show_predicted_points=show_predicted_points,
        candidate_interval=candidate_interval,
    )
    return _project_pareto(payload, objectives)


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


def _render_pareto(data, **options):
    styles = {
        name: dict(style) for name, style in (options.pop("series_kwargs", None) or {}).items()
    }
    symbols = {
        "Candidates": ("x", "x"),
        "Predicted Pareto front": ("D", "diamond"),
        "Predicted dominated": (".", "circle"),
        "Predicted infeasible": ("+", "cross"),
    }
    for item in data.series:
        if item.name not in symbols:
            continue
        style = styles.setdefault(item.name, {})
        if options.get("backend", "matplotlib") == "matplotlib":
            style.setdefault("marker", symbols[item.name][0])
        elif "marker_symbol" not in style:
            marker = dict(style.get("marker", {}))
            marker.setdefault("symbol", symbols[item.name][1])
            style["marker"] = marker
    return render_plot(data, series_kwargs=styles, **options)


def plot_pareto_front(
    values=None,
    *,
    study=None,
    data=None,
    layout="projection",
    columns=2,
    model=None,
    candidates=None,
    candidate_Y=None,
    prediction_X=None,
    predicted_Y=None,
    predicted_feasible=None,
    show_predicted_points=False,
    candidate_interval=None,
    **kwargs,
):
    """Render observed and/or predicted fronts, with optional unevaluated candidates.

    Pairwise panels use full-dimensional feasible dominance, not pairwise dominance.
    A prediction pool approximates the mean Pareto front over supplied points;
    it does not optimise the input domain or modify observed membership.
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
    optional = dict(
        model=model,
        candidates=candidates,
        candidate_Y=candidate_Y,
        prediction_X=prediction_X,
        predicted_Y=predicted_Y,
        predicted_feasible=predicted_feasible,
        candidate_interval=candidate_interval,
    )
    preparation.update({key: value for key, value in optional.items() if value is not None})
    if show_predicted_points:
        preparation["show_predicted_points"] = True
    if data is not None:
        if layout != "projection" or values is not None or preparation:
            raise ValueError(
                "Prepared data cannot be combined with objective inputs or pairwise layout."
            )
        return _render_pareto(data, **kwargs)
    if values is None and prediction_X is None and predicted_Y is None:
        raise ValueError("Provide objective values, a prediction pool or prepared data.")
    if "directions" not in preparation:
        raise ValueError("Specify one direction per objective.")
    objectives = preparation.pop("objectives", "all" if layout == "pairwise" else (0, 1))
    payload = _pareto_payload(values, **preparation)
    if layout == "pairwise":
        m = len(payload[0])
        indices = (
            tuple(range(m))
            if isinstance(objectives, str) and objectives == "all"
            else tuple(objectives)
        )
        if (
            len(indices) < 2
            or any(type(i) is not int or not 0 <= i < m for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Select at least two distinct valid objectives.")
        pairs = tuple(combinations(indices, 2))

        def panel(pair, options):
            prepared = _project_pareto(payload, pair)
            return _render_pareto(
                replace(prepared, title=f"{prepared.xlabel} / {prepared.ylabel}"), **options
            )

        return _panel_figure(pairs, panel, columns, kwargs)
    return _render_pareto(_project_pareto(payload, objectives), **kwargs)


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
