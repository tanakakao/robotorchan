"""Chance constraint aggregation for explicit scenario outcomes."""

from __future__ import annotations

import math

import torch
from torch import Tensor


class ChanceConstraint:
    """Aggregate final-axis scenarios into a nonpositive feasibility residual.

    The event is a strict upper threshold exceedance by default. A positive
    temperature uses a logistic approximation to the event indicator.
    With no temperature, the result is the exact empirical event fraction.
    This is a conditional scenario risk per posterior draw, not a posterior
    probability of feasibility or a statistical confidence bound.
    """

    def __init__(
        self,
        threshold: float,
        max_probability: float,
        *,
        upper: bool = True,
        temperature: float | None = None,
    ) -> None:
        if not math.isfinite(threshold) or not 0 <= max_probability <= 1:
            raise ValueError("Require finite threshold and probability in [0, 1].")
        if temperature is not None and not 0 < temperature < float("inf"):
            raise ValueError("temperature must be positive and finite.")
        self.threshold = threshold
        self.max_probability = max_probability
        self.upper = upper
        self.temperature = temperature

    def __call__(self, values: Tensor) -> Tensor:
        """Return event probability minus the allowed probability."""
        if (
            values.ndim < 1
            or values.shape[-1] == 0
            or not values.is_floating_point()
            or not torch.isfinite(values).all()
        ):
            raise ValueError("Require finite floating-point scenario outcomes.")
        delta = values - self.threshold if self.upper else self.threshold - values
        if self.temperature is None:
            events = (delta > 0).to(values)
        else:
            events = torch.sigmoid(delta / self.temperature)
        return events.mean(dim=-1) - self.max_probability
