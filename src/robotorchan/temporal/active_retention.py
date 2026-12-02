"""Arrival-safe adaptive retention for temporal active learning."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TemporalDriftRetention:
    """Compare adjacent arrival windows using standardized feature mean shifts.

    The mask method accepts a finite feature matrix. The callback interface uses
    scalar regression outcomes. For nominal labels, call mask with one-hot
    features rather than numeric class identifiers.
    A detected shift retains the recent window; otherwise all rows are retained.
    This is a heuristic, not a calibrated hypothesis test.
    """

    window_size: int = 10
    threshold: float = 2.0
    scale_floor: float = 1e-6

    def __post_init__(self) -> None:
        if type(self.window_size) is not int or self.window_size < 2:
            raise ValueError("Drift window must contain at least two rows")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("Threshold must be finite and positive")
        if not math.isfinite(self.scale_floor) or self.scale_floor <= 0:
            raise ValueError("Scale floor must be finite and positive")

    def score(self, features: Tensor) -> Tensor:
        if (
            features.ndim != 2
            or not features.shape[-1]
            or not features.is_floating_point()
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Expected finite floating drift features")
        n = self.window_size
        if len(features) < 2 * n:
            return features.new_zeros(())
        old, recent = features[-2 * n : -n], features[-n:]
        scale = ((old.var(0, unbiased=False) + recent.var(0, unbiased=False)) / 2).sqrt()
        return ((recent.mean(0) - old.mean(0)).abs() / scale.clamp_min(self.scale_floor)).max()

    def mask(self, features: Tensor) -> Tensor:
        score = self.score(features)
        keep = torch.ones(len(features), dtype=torch.bool, device=features.device)
        if score > self.threshold:
            keep[: -self.window_size] = False
        return keep

    def __call__(self, X: Tensor, Y: Tensor, arrivals: Tensor, clock: float) -> Tensor:
        """Use as select_training callback with scalar floating regression outcomes."""
        if (
            Y.shape != (len(X), 1)
            or arrivals.shape != (len(X),)
            or not math.isfinite(clock)
            or not torch.isfinite(arrivals).all()
            or (arrivals > clock).any()
            or (arrivals[1:] < arrivals[:-1]).any()
        ):
            raise ValueError("Expected scalar outcomes in resolved arrival order")
        return self.mask(Y)
