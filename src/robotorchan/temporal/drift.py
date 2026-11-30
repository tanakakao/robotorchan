"""Past-only predictive diagnostics and adaptive retraining decisions."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor


def predictive_residuals(Y: Tensor, mean: Tensor, variance: Tensor) -> tuple[Tensor, Tensor]:
    """Return standardized residuals and marginal Gaussian NLPD.

    Supply predictions made before observing Y, including observation noise.
    Missing outcomes (NaN) produce NaN diagnostics. Channels are independent
    diagnostics, not a joint multivariate likelihood.
    """
    if Y.shape != mean.shape or Y.shape != variance.shape:
        raise ValueError("Outcome and predictive moments must align")
    if any(t.dtype != Y.dtype or t.device != Y.device for t in (mean, variance)):
        raise ValueError("Predictive tensors must share dtype and device")
    if (
        not Y.is_floating_point()
        or torch.isinf(Y).any()
        or not torch.isfinite(mean).all()
        or not torch.isfinite(variance).all()
        or (variance <= 0).any()
    ):
        raise ValueError("Expected finite moments, positive variance and optional missing outcomes")
    residual = (Y - mean) / variance.sqrt()
    nlpd = 0.5 * (math.log(2 * math.pi) + variance.log() + residual.square())
    return residual, nlpd


@dataclass(frozen=True)
class CUSUMState:
    """Two-sided cumulative standardized residual statistics."""

    positive: float = 0.0
    negative: float = 0.0
    count: int = 0

    def update(
        self, residual: float, *, allowance: float = 0.5, threshold: float = 5.0
    ) -> tuple["CUSUMState", bool]:
        """Return updated state and threshold crossing without mutating input."""
        if not math.isfinite(allowance) or allowance < 0:
            raise ValueError("allowance must be finite and nonnegative")
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        if math.isnan(residual):
            return self, False
        if not math.isfinite(residual):
            raise ValueError("residual must be finite or NaN")
        positive = max(0.0, self.positive + residual - allowance)
        negative = max(0.0, self.negative - residual - allowance)
        state = CUSUMState(positive, negative, self.count + 1)
        return state, max(positive, negative) >= threshold


@dataclass(frozen=True)
class RetrainingPolicy:
    """Map diagnostic evidence and observation count to an update recommendation.

    A recommendation is not an executed fit. Reset observations_since_fit
    only after a successful fit. Severe evidence overrides the minimum interval.
    Thresholds require calibration on in-control data.
    """

    warning_threshold: float = 3.0
    retrain_threshold: float = 5.0
    min_interval: int = 10
    max_interval: int | None = None

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.warning_threshold)
            and math.isfinite(self.retrain_threshold)
            and 0 < self.warning_threshold < self.retrain_threshold
        ):
            raise ValueError("Expected positive ordered thresholds")
        if self.min_interval < 0:
            raise ValueError("min_interval must be nonnegative")
        if self.max_interval is not None and self.max_interval < max(1, self.min_interval):
            raise ValueError("max_interval must be positive and at least min_interval")

    def decide(
        self, score: float, *, observations_since_fit: int
    ) -> Literal["update", "forget", "window_refit", "full_refit"]:
        """Recommend a fixed update, forgetting, window fit or scheduled full fit."""
        if observations_since_fit < 0:
            raise ValueError("observations_since_fit must be nonnegative")
        if not math.isnan(score) and (not math.isfinite(score) or score < 0):
            raise ValueError("score must be nonnegative finite or NaN")
        if score >= self.retrain_threshold:
            return "window_refit"
        if self.max_interval is not None and observations_since_fit >= self.max_interval:
            return "full_refit"
        if score >= self.warning_threshold and observations_since_fit >= self.min_interval:
            return "forget"
        return "update"
