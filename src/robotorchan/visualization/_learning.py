"""Learning curves, pool selection and uncertainty reduction diagnostics."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._gp import _inputs, _ordered, _vector
from robotorchan.visualization._history import _axis, _values
from robotorchan.visualization._render import render_plot
from robotorchan.visualization._space import _point_scores


def prepare_learning_curve_data(
    scores: Mapping[str, Tensor],
    *,
    evaluations=None,
    metric="Score",
    interval=None,
):
    """Prepare aligned metric histories or repeated-run means and quantile bands.

    Each value is n checkpoints or runs by n checkpoints. Quantiles are
    empirical across runs, not confidence intervals on the mean.
    """
    if not scores:
        raise ValueError("At least one learning curve is required.")
    if interval is not None and not 0 < interval < 1:
        raise ValueError("interval must be between zero and one.")
    series = []
    n = None
    for name, values in scores.items():
        if values.ndim not in (1, 2) or not values.numel():
            raise ValueError("Scores must be checkpoints or runs by checkpoints.")
        if not values.is_floating_point() or not torch.isfinite(values).all():
            raise ValueError("Scores must be finite floating-point values.")
        if n is None:
            n = values.shape[-1]
        if values.shape[-1] != n:
            raise ValueError("Learning curves must share checkpoints.")
        axis = _axis(n, evaluations)
        lower = upper = label = None
        if values.ndim == 2:
            mean = values.mean(0)
            if interval is not None:
                tail = (1 - interval) / 2
                lower = _vector(torch.quantile(values, tail, dim=0))
                upper = _vector(torch.quantile(values, 1 - tail, dim=0))
                label = f"{interval:g} empirical run interval"
        else:
            if interval is not None:
                raise ValueError("Run intervals require repeated-run scores.")
            mean = values
        series.append(
            PlotSeries(name, axis, _vector(mean), lower=lower, upper=upper, interval_label=label)
        )
    return PlotData(tuple(series), "Learning curves", "Evaluations", metric)


def plot_learning_curve(scores=None, *, data=None, **kwargs):
    """Render learning curves from supplied metrics, without training models."""
    preparation = {}
    for key in ("evaluations", "metric", "interval"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if scores is None:
            raise ValueError("Provide scores or prepared data.")
        data = prepare_learning_curve_data(scores, **preparation)
    elif scores is not None or preparation:
        raise ValueError("Prepared data cannot be combined with scores.")
    return render_plot(data, **kwargs)


def prepare_pool_scores_data(scores: Tensor, *, selected_indices=None):
    """Show scores of a finite candidate pool in descending utility order.

    Selected indices refer to the original pool, not the sorted rank.
    Scores are individual utilities, not joint batch contributions.
    """
    scores = _values(scores)
    selected = torch.zeros(len(scores), dtype=torch.bool, device=scores.device)
    if selected_indices is not None:
        indices = torch.as_tensor(selected_indices, device=scores.device)
        if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("Selected indices must be an integer vector.")
        if ((indices < 0) | (indices >= len(scores))).any():
            raise ValueError("Selected index is outside the pool.")
        if len(indices.unique()) != len(indices):
            raise ValueError("Selected indices must be unique.")
        selected[indices.long()] = True
    order = scores.argsort(descending=True, stable=True)
    ranks = torch.arange(1, len(scores) + 1, device=scores.device)
    mask = selected[order]
    series = [PlotSeries("Pool scores", _vector(ranks), _vector(scores[order]))]
    if mask.any():
        series.append(
            PlotSeries(
                "Selected",
                _vector(ranks[mask]),
                _vector(scores[order][mask]),
                kind="scatter",
            )
        )
    return PlotData(tuple(series), "Candidate pool ranking", "Rank", "Utility")


def plot_pool_scores(scores=None, *, data=None, selected_indices=None, **kwargs):
    """Render finite-pool utility ranking and selected observations."""
    if data is None:
        if scores is None:
            raise ValueError("Provide scores or prepared data.")
        data = prepare_pool_scores_data(scores, selected_indices=selected_indices)
    elif scores is not None or selected_indices is not None:
        raise ValueError("Prepared data cannot be combined with pool inputs.")
    return render_plot(data, **kwargs)


def prepare_uncertainty_reduction_data(
    before_model,
    after_model,
    X: Tensor,
    *,
    dimension=0,
    output_index=None,
    statistic="variance",
):
    """Compare latent uncertainty on the same fixed slice before and after learning.

    Negative reductions remain visible; refitting may increase uncertainty.
    Neither model is conditioned, fitted or modified by this function.
    """
    if statistic not in ("variance", "std"):
        raise ValueError("statistic must be variance or std.")
    points = _ordered(X, dimension)
    before = _point_scores(before_model, points, output_index, statistic)
    after = _point_scores(after_model, points, output_index, statistic)
    axis = _vector(points[:, dimension])
    return PlotData(
        (
            PlotSeries("Before", axis, _vector(before)),
            PlotSeries("After", axis, _vector(after)),
            PlotSeries("Reduction", axis, _vector(before - after)),
        ),
        f"Latent posterior {statistic} reduction",
        f"x{dimension}",
        statistic,
    )


def plot_uncertainty_reduction(before_model=None, after_model=None, X=None, *, data=None, **kwargs):
    """Render before/after uncertainty and signed reduction."""
    preparation = {}
    for key in ("dimension", "output_index", "statistic"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if before_model is None or after_model is None or X is None:
            raise ValueError("Provide both models and X, or prepared data.")
        data = prepare_uncertainty_reduction_data(before_model, after_model, X, **preparation)
    elif any(v is not None for v in (before_model, after_model, X)) or preparation:
        raise ValueError("Prepared data cannot be combined with model inputs.")
    return render_plot(data, **kwargs)


def prepare_integrated_uncertainty_data(
    models,
    reference_X: Tensor,
    *,
    evaluations=None,
    output_index=None,
    weights=None,
):
    """Compare latent posterior variance over one explicit reference distribution.

    Models are supplied in evaluation order and are not trained here.
    Weights are normalized, so this is a weighted mean, not a volume integral.
    """
    _inputs(reference_X, 0)
    models = tuple(models)
    if not models:
        raise ValueError("Provide at least one model snapshot.")
    if weights is None:
        weights = reference_X.new_ones(len(reference_X))
    else:
        weights = torch.as_tensor(weights, device=reference_X.device, dtype=reference_X.dtype)
    if weights.shape != (len(reference_X),) or not torch.isfinite(weights).all():
        raise ValueError("Weights must be a finite aligned vector.")
    if (weights < 0).any() or not (weights > 0).any():
        raise ValueError("Weights must be nonnegative with positive mass.")
    weights = weights / weights.max()
    weights = weights / weights.sum()
    values = []
    for model in models:
        variance = _point_scores(model, reference_X, output_index, "variance")
        values.append(float((variance * weights.to(variance)).sum()))
    axis = _axis(len(models), evaluations)
    return PlotData(
        (PlotSeries("Reference mean variance", axis, tuple(values)),),
        "Integrated posterior uncertainty",
        "Evaluations",
        "Reference mean latent variance",
    )


def plot_integrated_uncertainty(models=None, reference_X=None, *, data=None, **kwargs):
    """Render reference-averaged posterior variance across model snapshots."""
    preparation = {}
    for key in ("evaluations", "output_index", "weights"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if models is None or reference_X is None:
            raise ValueError("Provide models and reference_X, or prepared data.")
        data = prepare_integrated_uncertainty_data(models, reference_X, **preparation)
    elif models is not None or reference_X is not None or preparation:
        raise ValueError("Prepared data cannot be combined with model inputs.")
    return render_plot(data, **kwargs)
