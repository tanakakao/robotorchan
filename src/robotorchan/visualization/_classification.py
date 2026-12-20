"""Classification plots using predictive probabilities rather than latent values."""

from __future__ import annotations

import torch
from torch import Tensor

from robotorchan.models.classification.calibration.metrics import expected_calibration_error
from robotorchan.models.classification.reliability.diagnostics import max_probability_reliability
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._field import FieldPlotData, render_field
from robotorchan.visualization._gp import _ordered, _vector
from robotorchan.visualization._render import render_plot


def _probabilities(probabilities):
    if probabilities.ndim != 2 or not len(probabilities):
        raise ValueError("Expected nonempty n by num_classes probabilities.")
    max_probability_reliability(probabilities)
    return probabilities


def _labels(probabilities, class_labels):
    if class_labels is None:
        class_labels = range(probabilities.shape[-1])
    labels = tuple(str(label) for label in class_labels)
    if len(labels) != probabilities.shape[-1] or len(set(labels)) != len(labels):
        raise ValueError("Provide distinct labels in probability-column order.")
    return labels


@torch.no_grad()
def _predict(model, X, predict_kwargs):
    if getattr(model, "training", False):
        raise ValueError("Call model.eval() before visualization.")
    probabilities = _probabilities(model.predict_proba(X, **(predict_kwargs or {})))
    if len(probabilities) != len(X):
        raise ValueError("Predictions must align with inputs.")
    return probabilities


@torch.no_grad()
def prepare_class_probability_data(
    model,
    X: Tensor,
    *,
    dimension=0,
    cumulative=False,
    predict_kwargs=None,
):
    """Prepare class probabilities or ordinal cumulative probabilities on a slice."""
    X = _ordered(X, dimension)
    probabilities = _predict(model, X, predict_kwargs)
    labels = _labels(probabilities, getattr(model, "class_labels", None))
    if cumulative:
        probabilities = probabilities.cumsum(-1)[:, :-1]
        labels = tuple(f"P(Y <= {label})" for label in labels[:-1])
    else:
        labels = tuple(f"Class {label}" for label in labels)
    series = tuple(
        PlotSeries(label, _vector(X[:, dimension]), _vector(probabilities[:, i]))
        for i, label in enumerate(labels)
    )
    title = "Ordinal cumulative probabilities" if cumulative else "Class probabilities"
    return PlotData(series, title, f"x{dimension}", "Probability")


def plot_class_probability(
    model=None, X=None, *, data=None, dimension=0, predict_kwargs=None, **kwargs
):
    """Draw posterior-predictive class probabilities."""
    if data is None:
        if model is None or X is None:
            raise ValueError("Provide model and X, or prepared data.")
        data = prepare_class_probability_data(
            model, X, dimension=dimension, predict_kwargs=predict_kwargs
        )
    elif model is not None or X is not None or predict_kwargs is not None:
        raise ValueError("Prepared data cannot be combined with prediction inputs.")
    return render_plot(data, **kwargs)


def plot_ordinal_probability(
    model=None, X=None, *, data=None, dimension=0, cumulative=False, predict_kwargs=None, **kwargs
):
    """Draw ordinal class or cumulative probabilities in model class order."""
    if data is None:
        if model is None or X is None:
            raise ValueError("Provide model and X, or prepared data.")
        data = prepare_class_probability_data(
            model, X, dimension=dimension, cumulative=cumulative, predict_kwargs=predict_kwargs
        )
    elif model is not None or X is not None or predict_kwargs is not None:
        raise ValueError("Prepared data cannot be combined with prediction inputs.")
    return render_plot(data, **kwargs)


def _targets(probabilities, targets):
    if targets.shape != probabilities.shape[:-1] or targets.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Targets must be aligned integer class indices.")
    if ((targets < 0) | (targets >= probabilities.shape[-1])).any():
        raise ValueError("Invalid target class index.")
    return targets.to(device=probabilities.device, dtype=torch.long)


def prepare_reliability_data(
    probabilities: Tensor, targets: Tensor, *, n_bins=15, class_index=None
):
    """Prepare confidence or one-vs-rest calibration using nonempty equal-width bins."""
    probabilities = _probabilities(probabilities)
    targets = _targets(probabilities, targets)
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    if class_index is None:
        confidence, predicted = probabilities.max(-1)
        observed = predicted.eq(targets).to(probabilities)
        ece = expected_calibration_error(probabilities, targets, n_bins=n_bins)
        title = f"Confidence reliability (ECE={float(ece):.3g})"
    else:
        if not 0 <= class_index < probabilities.shape[-1]:
            raise ValueError("Invalid class_index.")
        confidence = probabilities[:, class_index]
        observed = targets.eq(class_index).to(probabilities)
        title = f"Class {class_index} reliability"
    boundaries = torch.linspace(0, 1, n_bins + 1, device=confidence.device, dtype=confidence.dtype)
    indices = torch.bucketize(confidence, boundaries[1:-1], right=True)
    xs, ys = [], []
    for i in range(n_bins):
        mask = indices == i
        if mask.any():
            xs.append(float(confidence[mask].mean()))
            ys.append(float(observed[mask].mean()))
    return PlotData(
        (
            PlotSeries("Ideal", (0.0, 1.0), (0.0, 1.0)),
            PlotSeries("Observed frequency", tuple(xs), tuple(ys), kind="scatter"),
        ),
        title,
        "Mean predicted probability",
        "Observed frequency",
    )


def plot_reliability_diagram(
    probabilities=None, targets=None, *, data=None, n_bins=15, class_index=None, **kwargs
):
    """Draw classification reliability without calibrating or fitting the model."""
    if data is None:
        if probabilities is None or targets is None:
            raise ValueError("Provide probabilities and targets, or prepared data.")
        data = prepare_reliability_data(
            probabilities, targets, n_bins=n_bins, class_index=class_index
        )
    elif probabilities is not None or targets is not None:
        raise ValueError("Prepared data cannot be combined with probabilities.")
    return render_plot(data, **kwargs)


def prepare_confusion_matrix_data(probabilities: Tensor, targets: Tensor, *, normalize=False):
    """Count rows of actual classes and columns of argmax-predicted classes."""
    probabilities = _probabilities(probabilities)
    targets = _targets(probabilities, targets)
    k = probabilities.shape[-1]
    predicted = probabilities.argmax(-1)
    counts = torch.bincount(targets * k + predicted, minlength=k * k).reshape(k, k)
    if normalize:
        counts = counts.to(probabilities)
        counts = counts / counts.sum(-1, keepdim=True).clamp_min(1)
    axis = tuple(float(i) for i in range(k))
    return FieldPlotData(
        axis,
        axis,
        tuple(_vector(row) for row in counts),
        "Confusion matrix",
        "Predicted class index",
        "Actual class index",
        "Row proportion" if normalize else "Count",
    )


def plot_confusion_matrix(
    probabilities=None, targets=None, *, data=None, normalize=False, **kwargs
):
    """Render confusion counts or row-normalized proportions as a heatmap."""
    if data is None:
        if probabilities is None or targets is None:
            raise ValueError("Provide probabilities and targets, or prepared data.")
        data = prepare_confusion_matrix_data(probabilities, targets, normalize=normalize)
    elif probabilities is not None or targets is not None:
        raise ValueError("Prepared data cannot be combined with probabilities.")
    return render_field(data, kind="heatmap", **kwargs)


@torch.no_grad()
def prepare_classification_uncertainty_data(
    model, X: Tensor, *, dimension=0, statistic="entropy", predict_kwargs=None
):
    """Use predictive entropy, confidence or native epistemic mutual information."""
    X = _ordered(X, dimension)
    if statistic == "mutual_information":
        if getattr(model, "training", False):
            raise ValueError("Call model.eval() before visualization.")
        values = model.mutual_information(X, **(predict_kwargs or {}))
    else:
        probabilities = _predict(model, X, predict_kwargs)
        if statistic == "entropy":
            safe = torch.where(probabilities == 0, 1.0, probabilities)
            values = -(probabilities * safe.log()).sum(-1)
        elif statistic == "confidence":
            values = max_probability_reliability(probabilities)
        else:
            raise ValueError("Unknown classification uncertainty statistic.")
    if values.shape != (len(X),):
        raise ValueError("Expected one uncertainty value per input.")
    label = statistic.replace("_", " ").capitalize()
    return PlotData(
        (PlotSeries(label, _vector(X[:, dimension]), _vector(values)),),
        label,
        f"x{dimension}",
        label,
    )


def plot_classification_uncertainty(
    model=None,
    X=None,
    *,
    data=None,
    dimension=0,
    statistic="entropy",
    predict_kwargs=None,
    **kwargs,
):
    """Draw classification uncertainty without confusing it with latent variance."""
    if data is None:
        if model is None or X is None:
            raise ValueError("Provide model and X, or prepared data.")
        data = prepare_classification_uncertainty_data(
            model, X, dimension=dimension, statistic=statistic, predict_kwargs=predict_kwargs
        )
    elif model is not None or X is not None or predict_kwargs is not None:
        raise ValueError("Prepared data cannot be combined with prediction inputs.")
    return render_plot(data, **kwargs)


@torch.no_grad()
def prepare_decision_boundary_data(
    model,
    bounds: Tensor,
    *,
    dimensions=(0, 1),
    fixed_values=None,
    resolution=50,
    class_index=None,
    predict_kwargs=None,
):
    """Prepare argmax class regions or one class probability on a continuous slice."""
    if bounds.ndim != 2 or bounds.shape[0] != 2 or not bounds.is_floating_point():
        raise ValueError("bounds must be a floating-point 2 by d tensor.")
    if not torch.isfinite(bounds).all() or (bounds[0] > bounds[1]).any():
        raise ValueError("Invalid bounds.")
    a, b = dimensions
    d = bounds.shape[1]
    if a == b or not 0 <= a < d or not 0 <= b < d:
        raise ValueError("Choose two distinct valid dimensions.")
    if any(bounds[0, i] >= bounds[1, i] for i in dimensions):
        raise ValueError("Selected bounds must have positive width.")
    if type(resolution) is not int or not 2 <= resolution <= 256:
        raise ValueError("resolution must be an integer between 2 and 256.")
    if fixed_values is None:
        if d > 2:
            raise ValueError("Provide fixed_values for omitted dimensions.")
        fixed_values = bounds[0]
    if fixed_values.shape != (d,) or not torch.isfinite(fixed_values).all():
        raise ValueError("fixed_values must be a finite d-vector.")
    fixed_values = fixed_values.to(bounds)
    other = [i for i in range(d) if i not in dimensions]
    if (
        other
        and (
            (fixed_values[other] < bounds[0, other]) | (fixed_values[other] > bounds[1, other])
        ).any()
    ):
        raise ValueError("Fixed coordinates must lie within bounds.")
    x = torch.linspace(
        bounds[0, a], bounds[1, a], resolution, device=bounds.device, dtype=bounds.dtype
    )
    y = torch.linspace(
        bounds[0, b], bounds[1, b], resolution, device=bounds.device, dtype=bounds.dtype
    )
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    points = fixed_values.expand(resolution**2, d).clone()
    points[:, a], points[:, b] = xx.flatten(), yy.flatten()
    probabilities = torch.cat([_predict(model, part, predict_kwargs) for part in points.split(512)])
    labels = _labels(probabilities, getattr(model, "class_labels", None))
    if class_index is None:
        values = probabilities.argmax(-1)
        mapping = ", ".join(f"{i}={label}" for i, label in enumerate(labels))
        title = f"Argmax decision regions ({mapping})"
        label = "Class index"
    else:
        if not 0 <= class_index < len(labels):
            raise ValueError("Invalid class_index.")
        values = probabilities[:, class_index]
        title = f"Class {labels[class_index]} probability"
        label = "Probability"
    if other:
        fixed = ", ".join(f"x{i}={float(fixed_values[i]):g}" for i in other)
        title += f" ({fixed})"
    return FieldPlotData(
        _vector(x),
        _vector(y),
        tuple(_vector(row) for row in values.reshape(resolution, resolution)),
        title,
        f"x{a}",
        f"x{b}",
        label,
    )


def plot_decision_boundary(model=None, bounds=None, *, data=None, **kwargs):
    """Render decision regions (heatmap only) or a class probability field."""
    preparation = {}
    for key in ("dimensions", "fixed_values", "resolution", "class_index", "predict_kwargs"):
        if key in kwargs:
            preparation[key] = kwargs.pop(key)
    if data is None:
        if model is None or bounds is None:
            raise ValueError("Provide model and bounds, or prepared data.")
        data = prepare_decision_boundary_data(model, bounds, **preparation)
    elif model is not None or bounds is not None or preparation:
        raise ValueError("Prepared data cannot be combined with prediction inputs.")
    kind = kwargs.pop("kind", "heatmap")
    if data.zlabel == "Class index" and kind != "heatmap":
        raise ValueError("Discrete class regions require a heatmap.")
    return render_field(data, kind=kind, **kwargs)
