"""Horizon-wise categorical forecast evaluation with explicit missing labels."""

from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.temporal.classification_forecast import _check_probabilities


@dataclass(frozen=True)
class TemporalClassificationMetrics:
    """Per-horizon scores; Brier sums over the complete class simplex."""

    count: Tensor
    accuracy: Tensor
    nll: Tensor
    brier: Tensor
    ece: Tensor
    ordinal_mae: Tensor | None
    ranked_probability_score: Tensor | None


def evaluate_classification_forecast(
    probabilities: Tensor,
    targets: Tensor,
    *,
    ordinal: bool = False,
    n_bins: int = 10,
) -> TemporalClassificationMetrics:
    """Evaluate (origins, horizons, classes) probabilities against class indices.

    targets is (origins, horizons), with NaN indicating unavailable labels
    in floating tensors. Class indices are zero-based. Accuracy uses MAP,
    ECE uses equal-width top-label confidence bins, and ordinal MAE uses
    the predictive median (Bayes decision under absolute rank loss).
    Ranked probability score sums squared cumulative errors over C-1
    nontrivial thresholds. Empty horizons return NaN, not zero.
    """
    if (
        probabilities.ndim != 3
        or not all(probabilities.shape)
        or probabilities.shape[-1] < 2
        or targets.shape != probabilities.shape[:-1]
        or targets.device != probabilities.device
        or targets.dtype == torch.bool
        or targets.is_complex()
    ):
        raise ValueError("Expected aligned (origins, horizons, classes) and class indices")
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    p = _check_probabilities(probabilities, tuple(probabilities.shape))
    c = p.shape[-1]
    valid = (
        ~torch.isnan(targets)
        if targets.is_floating_point()
        else torch.ones_like(targets, dtype=torch.bool)
    )
    y = torch.where(valid, targets, 0)
    if (
        not torch.isfinite(y).all()
        or (y < 0).any()
        or (y >= c).any()
        or (y != y.long()).any()
    ):
        raise ValueError("Targets must be valid integer class indices or NaN")
    y = y.long()
    count = valid.sum(0)

    def average(values: Tensor) -> Tensor:
        total = torch.where(valid, values, 0.0).sum(0)
        return torch.where(count > 0, total / count.clamp_min(1), float("nan"))

    actual = torch.nn.functional.one_hot(y, num_classes=c).to(p)
    confidence, prediction = p.max(-1)
    correct = (prediction == y).to(p)
    true_p = p.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    nll = average(-true_p.clamp_min(torch.finfo(p.dtype).tiny).log())
    brier = average((p - actual).square().sum(-1))
    bin_id = (confidence * n_bins).long().clamp_max(n_bins - 1)
    calibration = p.new_zeros(count.shape)
    for i in range(n_bins):
        mask = valid & (bin_id == i)
        calibration += torch.where(mask, correct - confidence, 0.0).sum(0).abs()
    ece = torch.where(count > 0, calibration / count.clamp_min(1), float("nan"))
    mae, rps = None, None
    if ordinal:
        cumulative = p.cumsum(-1)[..., :-1]
        median = (cumulative < 0.5).sum(-1)
        mae = average((median - y).abs().to(p))
        rps = average((cumulative - actual.cumsum(-1)[..., :-1]).square().sum(-1))
    return TemporalClassificationMetrics(count, average(correct), nll, brier, ece, mae, rps)
