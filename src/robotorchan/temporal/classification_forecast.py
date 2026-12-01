"""Temporal classification forecasts in observation probability space."""

from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.models.classification.base import ClassificationModelMixin


@dataclass(frozen=True)
class ClassificationForecastResult:
    """Probabilities (..., H, C), optional probability and label trajectories.

    Probability samples have shape (B, ..., H, C); label samples are
    class indices of shape (B, ..., H). Labels are conditionally independent
    given the sampled probability trajectory for fixed future inputs.
    Recursive results instead have history-dependent conditional probabilities.
    """

    probabilities: Tensor
    probability_samples: Tensor | None = None
    label_samples: Tensor | None = None
    recursive: bool = False
    scenario_mixture: bool = False
    task_axis: bool = False

    @property
    def predictive_entropy(self) -> Tensor:
        """Total uncertainty of the categorical observation."""
        p = self.probabilities
        return -torch.special.xlogy(p, p).sum(-1)

    @property
    def epistemic_variance(self) -> Tensor | None:
        """Epistemic variance for fixed inputs; undefined for uncertain inputs or histories."""
        if self.recursive or self.scenario_mixture or self.probability_samples is None:
            return None
        return self.probability_samples.var(0, unbiased=False)

    @property
    def mutual_information(self) -> Tensor | None:
        """Marginal BALD for fixed inputs; undefined for recursive histories."""
        if self.recursive or self.scenario_mixture or self.probability_samples is None:
            return None
        p = self.probability_samples
        mean = p.mean(0)
        entropy = -torch.special.xlogy(mean, mean).sum(-1)
        conditional = -torch.special.xlogy(p, p).sum(-1).mean(0)
        return (entropy - conditional).clamp_min(0)

    def event_probability(self, classes: tuple[int, ...]) -> Tensor:
        """Probability of at least one selected class over the horizon.

        This uses entire sampled label trajectories, rather than multiplying
        marginal probabilities. Requires conditional label draws.
        """
        if self.label_samples is None:
            raise ValueError("Label trajectories are required")
        if not classes or any(
            type(c) is not int or not 0 <= c < self.probabilities.shape[-1] for c in classes
        ):
            raise ValueError("Expected valid class indices")
        indices = self.label_samples.new_tensor(classes)
        horizon_dim = -2 if self.task_axis else -1
        event = torch.isin(self.label_samples, indices).any(horizon_dim)
        return event.to(self.probabilities.dtype).mean(0)


def _check_probabilities(p: Tensor, shape: tuple[int, ...]) -> Tensor:
    if p.shape != shape or not p.is_floating_point() or not torch.isfinite(p).all():
        raise ValueError("Expected finite aligned class probabilities")
    tolerance = 100 * torch.finfo(p.dtype).eps
    if (
        (p < -tolerance).any()
        or (p > 1 + tolerance).any()
        or ((p.sum(-1) - 1).abs() > tolerance).any()
    ):
        raise ValueError("Class probabilities must lie on the simplex")
    p = p.clamp(0, 1)
    return p / p.sum(-1, keepdim=True)


def classification_forecast(
    model: ClassificationModelMixin,
    X: Tensor,
    *,
    num_samples: int = 0,
    sample_labels: bool = False,
) -> ClassificationForecastResult:
    """Forecast known future inputs through the existing classification API.

    For probability-only forecasts reuse predict_proba. For joint draws,
    call sample_class_probabilities on all horizon rows at once. Temporal
    dependence is determined by the underlying model's sampling contract.
    A deterministic non-GP probability estimator is not a joint GP posterior.
    """
    if (
        X.ndim < 2
        or not X.shape[-2]
        or not X.shape[-1]
        or not X.is_floating_point()
        or not torch.isfinite(X).all()
    ):
        raise ValueError("Expected finite floating (..., H, d) inputs")
    if type(num_samples) is not int or num_samples < 0:
        raise ValueError("num_samples must be a nonnegative integer")
    if sample_labels and not num_samples:
        raise ValueError("Label sampling requires probability samples")
    expected = (*X.shape[:-1], model.num_classes)
    if num_samples:
        samples = model.sample_class_probabilities(X, sample_shape=torch.Size([num_samples]))
        if X.shape[-2] == 1 and samples.shape == (num_samples, *expected[:-2], expected[-1]):
            samples = samples.unsqueeze(-2)
        samples = _check_probabilities(samples, (num_samples, *expected))
        labels = torch.distributions.Categorical(probs=samples).sample() if sample_labels else None
        return ClassificationForecastResult(samples.mean(0), samples, labels)
    p = model.predict_proba(X)
    if X.shape[-2] == 1 and p.shape == (*expected[:-2], expected[-1]):
        p = p.unsqueeze(-2)
    return ClassificationForecastResult(_check_probabilities(p, expected))
