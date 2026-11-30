"""Time-task probability forecasts with a separate task axis."""

import torch
from torch import Tensor

from robotorchan.models.classification.base import ClassificationModelMixin
from robotorchan.models.classification.binary.standard.multitask import (
    KroneckerMultiTaskBinaryGPClassifier,
)
from robotorchan.temporal.classification_forecast import (
    ClassificationForecastResult,
    _check_probabilities,
    classification_forecast,
)


def multitask_classification_forecast(
    model: ClassificationModelMixin,
    X: Tensor,
    *,
    task_ids: Tensor | None = None,
    task_feature: int = -1,
    num_samples: int = 0,
    sample_labels: bool = False,
) -> ClassificationForecastResult:
    """Return (H, T, C) probabilities and (B, H, T) label paths.

    X is a two-dimensional grid of shared temporal features, without the
    task column. Supply task_ids for a long-format classifier; otherwise
    use a block-design classifier with its native task ordering.
    All long-format rows are evaluated together to retain task/time
    covariance. Native multiclass/ordinal block sampling likewise flattens
    the grid internally. The binary block classifier treats time rows as
    batch dimensions, so use its long-format counterpart for joint paths.
    """
    if (
        X.ndim != 2
        or not all(X.shape)
        or not X.is_floating_point()
        or not torch.isfinite(X).all()
    ):
        raise ValueError("Expected finite shared (H, d) input rows")
    if type(num_samples) is not int or num_samples < 0:
        raise ValueError("num_samples must be nonnegative")
    if sample_labels and not num_samples:
        raise ValueError("Label sampling requires probability samples")
    h, d = X.shape
    c = model.num_classes
    if task_ids is not None:
        if (
            task_ids.ndim != 1
            or not len(task_ids)
            or task_ids.device != X.device
            or not torch.isfinite(task_ids).all()
            or (task_ids != task_ids.long()).any()
            or (task_ids < 0).any()
            or len(torch.unique(task_ids)) != len(task_ids)
        ):
            raise ValueError("Expected unique nonnegative integer task IDs")
        if hasattr(model, "block_input_dim"):
            raise ValueError("Block-design models use their native task order")
        if hasattr(model, "num_tasks") and (task_ids >= model.num_tasks).any():
            raise ValueError("Unknown task ID")
        if not -(d + 1) <= task_feature <= d:
            raise ValueError("task_feature is outside the expanded input")
        dim = task_feature % (d + 1)
        if hasattr(model, "task_feature") and model.task_feature != dim:
            raise ValueError("Task feature must match the fitted model")
        t = len(task_ids)
        data = X[:, None, :].expand(h, t, d)
        tasks = task_ids.to(X).view(1, t, 1).expand(h, t, 1)
        long_X = torch.cat((data[..., :dim], tasks, data[..., dim:]), -1).reshape(h * t, d + 1)
        result = classification_forecast(
            model, long_X, num_samples=num_samples, sample_labels=sample_labels
        )
        samples = result.probability_samples
        labels = result.label_samples
        return ClassificationForecastResult(
            result.probabilities.reshape(h, t, c),
            None if samples is None else samples.reshape(num_samples, h, t, c),
            None if labels is None else labels.reshape(num_samples, h, t),
            task_axis=True,
        )
    if getattr(model, "block_input_dim", None) != d:
        raise ValueError("Supply task_ids for a long-format model or use a block-design model")
    t = model.num_tasks
    if num_samples and isinstance(model, KroneckerMultiTaskBinaryGPClassifier):
        raise ValueError("Use long-format MultiTaskBinaryGPClassifier for joint time-task draws")
    if num_samples:
        samples = model.sample_class_probabilities(X, sample_shape=torch.Size([num_samples]))
        samples = _check_probabilities(samples, (num_samples, h, t, c))
        labels = torch.distributions.Categorical(probs=samples).sample() if sample_labels else None
        return ClassificationForecastResult(samples.mean(0), samples, labels, task_axis=True)
    p = _check_probabilities(model.predict_proba(X), (h, t, c))
    return ClassificationForecastResult(p, task_axis=True)
