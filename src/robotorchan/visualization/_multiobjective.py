"""Observed and predicted multiobjective fronts and dominated hypervolume histories."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations, pairwise
from statistics import NormalDist
from warnings import warn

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
from robotorchan.visualization._pareto_domain import _conditional_pools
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
    show_predicted_front=False,
    bounds=None,
    fixed_features=None,
    group_by=None,
    group_values=None,
    sampling="auto",
    resolution=50,
    num_samples=1024,
    seed=0,
    input_constraint=None,
    output_constraint=None,
):
    """Prepare full-dimensional point groups once, before any axis projection."""
    explicit = prediction_X is not None or predicted_Y is not None
    domain_options = (
        bounds is not None
        or fixed_features is not None
        or group_by is not None
        or group_values is not None
        or sampling != "auto"
        or resolution != 50
        or num_samples != 1024
        or seed != 0
    )
    if explicit and domain_options:
        raise ValueError(
            "Automatic domain options cannot be combined with explicit prediction data."
        )
    automatic = not explicit and (show_predicted_front or domain_options)
    if automatic and model is None:
        raise ValueError("Automatic prediction pools require a model.")
    if automatic and predicted_feasible is not None:
        raise ValueError("Use output_constraint for automatic pools, not predicted_feasible.")
    if input_constraint is not None and not (automatic or prediction_X is not None):
        raise ValueError("input_constraint requires prediction inputs.")
    if output_constraint is not None and not (automatic or explicit):
        raise ValueError("output_constraint requires a prediction pool.")
    if candidates is not None and candidate_Y is not None:
        raise ValueError("Specify candidates or candidate_Y, not both.")
    if prediction_X is not None and predicted_Y is not None:
        raise ValueError("Specify prediction_X or predicted_Y, not both.")
    if (candidates is not None or prediction_X is not None) and model is None:
        raise ValueError("Provide a model for candidates or prediction_X.")
    if model is not None and candidates is None and prediction_X is None and not automatic:
        raise ValueError("model requires candidates or prediction_X.")
    if candidate_interval is not None:
        if not 0 < candidate_interval < 1:
            raise ValueError("candidate_interval must be between zero and one.")
        if candidates is None:
            raise ValueError("candidate_interval requires model and candidates.")
    if values is None and not (explicit or automatic):
        raise ValueError("Provide observed values or a prediction pool.")
    if values is None and feasible is not None:
        raise ValueError("feasible requires observed values.")
    if not (explicit or automatic) and (predicted_feasible is not None or show_predicted_points):
        raise ValueError("Predicted point options require a prediction pool.")
    error = None
    if candidates is not None:
        candidate_Y, error = _predict_pareto_values(
            model, candidates, "candidates", candidate_interval
        )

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
    if automatic:
        pools = _conditional_pools(
            model,
            bounds=bounds,
            fixed_features=fixed_features,
            group_by=group_by,
            group_values=group_values,
            sampling=sampling,
            resolution=resolution,
            num_samples=num_samples,
            seed=seed,
        )
    elif prediction_X is not None:
        pools = [(None, prediction_X)]
    else:
        pools = []
    for label, X in pools:
        Y, mask = _predict_conditional(model, X, input_constraint, predicted_feasible)
        has_front = _append_predicted(
            groups, Y, directions, mask, output_constraint, show_predicted_points, label
        )
        if automatic and not has_front:
            warn(
                f"No feasible predicted Pareto points for {label or 'the selected domain'}.",
                stacklevel=3,
            )
    if predicted_Y is not None:
        _append_predicted(
            groups,
            predicted_Y,
            directions,
            predicted_feasible,
            output_constraint,
            show_predicted_points,
            None,
        )
    if candidate_Y is not None:
        groups.append(("Candidates", candidate_Y, error))
    if not groups:
        raise ValueError("No feasible predicted points to display; enable show_predicted_points.")
    return names, groups


def _constraint_mask(values, constraint, name):
    mask = constraint(values)
    if mask is None:
        raise ValueError(f"{name} must return an aligned boolean vector.")
    return _feasible(values, mask)


@torch.no_grad()
def _predict_conditional(model, X, input_constraint, feasible):
    if input_constraint is not None:
        if not isinstance(X, Tensor) or X.ndim != 2 or not all(X.shape):
            raise ValueError("prediction_X must be a nonempty n by d tensor.")
        if not X.is_floating_point() or not torch.isfinite(X).all():
            raise ValueError("prediction_X must contain finite floating-point inputs.")
        keep = _constraint_mask(X, input_constraint, "input_constraint")
        if not keep.any():
            raise ValueError("No prediction inputs satisfy input_constraint.")
        if feasible is not None:
            feasible = _feasible(X, feasible)[keep]
        X = X[keep]
    Y, _ = _predict_pareto_values(model, X, "prediction_X")
    return Y, feasible


@torch.no_grad()
def _append_predicted(groups, Y, directions, feasible, output_constraint, show_points, label):
    if output_constraint is not None:
        feasible = _feasible(Y, feasible) & _constraint_mask(
            Y, output_constraint, "output_constraint"
        )
    mask, front = _front_masks(Y, directions, feasible)
    suffix = f" ({label})" if label is not None else ""
    if show_points:
        for name, selected in (
            ("Predicted dominated", mask & ~front),
            ("Predicted infeasible", ~mask),
        ):
            if selected.any():
                groups.append((name + suffix, Y[selected], None))
    if front.any():
        groups.append(("Predicted Pareto front" + suffix, Y[front], None))
    return bool(front.any())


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
    show_predicted_front=False,
    bounds=None,
    fixed_features=None,
    group_by=None,
    group_values=None,
    sampling="auto",
    resolution=50,
    num_samples=1024,
    seed=0,
    input_constraint=None,
    output_constraint=None,
):
    """Project observed and independently predicted nondominated fronts.

    Candidate coordinates are model posterior means (or explicit candidate_Y),
    never members of either dominance calculation. Prediction_X defines a finite
    input pool, or predicted_Y supplies its objective values directly.
    With show_predicted_front=True (or domain options), finite pools are generated
    over bounds or retained raw training limits, optionally conditioned or grouped.
    Input constraints filter before prediction; output constraints filter means.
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
        show_predicted_front=show_predicted_front,
        bounds=bounds,
        fixed_features=fixed_features,
        group_by=group_by,
        group_values=group_values,
        sampling=sampling,
        resolution=resolution,
        num_samples=num_samples,
        seed=seed,
        input_constraint=input_constraint,
        output_constraint=output_constraint,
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


def _front_styles(data, observed, predicted, direction=None):
    if observed not in ("scatter", "line", "step") or predicted not in ("scatter", "line"):
        raise ValueError("Unknown front style; use scatter, line or observed step.")
    if data.title.startswith("Full-dimensional") and (
        observed != "scatter" or predicted != "scatter"
    ):
        raise ValueError("Line and step front styles require exactly two objectives.")
    series = []
    for item in data.series:
        selected = (
            observed
            if item.name == "Pareto front"
            else predicted
            if item.name.startswith("Predicted Pareto front")
            else "scatter"
        )
        if selected == "scatter" or len(item.x) == 1:
            series.append(item)
            continue
        points = sorted(set(zip(item.x, item.y, strict=True)))
        if len(points) == 1:
            series.append(item)
            continue
        if selected == "step":
            if direction is None:
                raise ValueError(
                    "Observed step style requires objective directions, not prepared data."
                )
            stepped = [points[0]]
            for left, right in pairwise(points):
                stepped.append(
                    (left[0], right[1]) if direction == "maximize" else (right[0], left[1])
                )
                stepped.append(right)
            points = stepped
        x, y = zip(*points, strict=True)
        series.append(replace(item, x=x, y=y, kind="line"))
    return replace(data, series=tuple(series))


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
        label = item.name.split(" (", 1)[0]
        if item.kind == "line" and label.startswith("Predicted Pareto front"):
            style = styles.setdefault(item.name, {})
            if options.get("backend", "matplotlib") == "matplotlib":
                if "ls" not in style:
                    style.setdefault("linestyle", "--")
            elif "line_dash" not in style:
                line = dict(style.get("line", {}))
                line.setdefault("dash", "dash")
                style["line"] = line
            continue
        if item.kind == "scatter" and label in ("Dominated", "Predicted dominated"):
            style = styles.setdefault(item.name, {})
            style.setdefault(
                "alpha" if options.get("backend", "matplotlib") == "matplotlib" else "opacity", 0.3
            )
        if item.kind == "line" or label not in symbols:
            continue
        style = styles.setdefault(item.name, {})
        if options.get("backend", "matplotlib") == "matplotlib":
            style.setdefault("marker", symbols[label][0])
        elif "marker_symbol" not in style:
            marker = dict(style.get("marker", {}))
            marker.setdefault("symbol", symbols[label][1])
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
    show_predicted_front=False,
    bounds=None,
    fixed_features=None,
    group_by=None,
    group_values=None,
    sampling="auto",
    resolution=50,
    num_samples=1024,
    seed=0,
    input_constraint=None,
    output_constraint=None,
    observed_front_style="scatter",
    predicted_front_style=None,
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
        bounds=bounds,
        fixed_features=fixed_features,
        group_by=group_by,
        group_values=group_values,
        input_constraint=input_constraint,
        output_constraint=output_constraint,
    )
    preparation.update({key: value for key, value in optional.items() if value is not None})
    for key, value, default in (
        ("show_predicted_front", show_predicted_front, False),
        ("sampling", sampling, "auto"),
        ("resolution", resolution, 50),
        ("num_samples", num_samples, 1024),
        ("seed", seed, 0),
    ):
        if value != default:
            preparation[key] = value
    if show_predicted_points:
        preparation["show_predicted_points"] = True
    if data is not None:
        if layout != "projection" or values is not None or preparation:
            raise ValueError(
                "Prepared data cannot be combined with objective inputs or pairwise layout."
            )
        return _render_pareto(
            _front_styles(data, observed_front_style, predicted_front_style or "scatter"),
            **kwargs,
        )
    if "directions" not in preparation:
        raise ValueError("Specify one direction per objective.")
    objectives = preparation.pop("objectives", "all" if layout == "pairwise" else (0, 1))
    payload = _pareto_payload(values, **preparation)
    automatic = (
        prediction_X is None
        and predicted_Y is None
        and (
            show_predicted_front
            or bounds is not None
            or fixed_features is not None
            or group_by is not None
            or group_values is not None
            or sampling != "auto"
            or resolution != 50
            or num_samples != 1024
            or seed != 0
        )
    )
    predicted_style = predicted_front_style or (
        "line" if automatic and len(payload[0]) == 2 else "scatter"
    )
    if len(payload[0]) != 2 and (observed_front_style != "scatter" or predicted_style != "scatter"):
        raise ValueError("Line and step front styles require exactly two objectives.")

    def project(pair):
        return _front_styles(
            _project_pareto(payload, pair),
            observed_front_style,
            predicted_style,
            direction=preparation["directions"][pair[0]],
        )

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
            prepared = project(pair)
            return _render_pareto(
                replace(prepared, title=f"{prepared.xlabel} / {prepared.ylabel}"), **options
            )

        return _panel_figure(pairs, panel, columns, kwargs)
    return _render_pareto(project(objectives), **kwargs)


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
