"""Scenario-based costs for independently selected temporal outputs."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TemporalCostEstimate:
    """Expected total cost for ranking and conservative reservation cost."""

    expected: Tensor
    reservation: Tensor


class TemporalScenarioCost:
    """Estimate joint batch costs from deterministic or stochastic scenarios.

    The callback receives expanded input rows and their boolean paid mask.
    It returns positive selected costs with shape [s, ..., q, m]. Unselected
    costs may be NaN. Scenarios represent joint cost draws, retaining dependence
    between evaluations. Reservation is the empirical upper quantile of total
    cost, not a guarantee that actual spending cannot exceed the budget.
    """

    def __init__(
        self,
        scenarios: Callable[[Tensor, Tensor], Tensor],
        *,
        confidence: float = 0.95,
    ) -> None:
        if not math.isfinite(confidence) or not 0 < confidence <= 1:
            raise ValueError("Cost confidence must lie in (0, 1]")
        self.scenarios = scenarios
        self.confidence = confidence

    def __call__(self, X: Tensor, mask: Tensor) -> TemporalCostEstimate:
        """Aggregate selected costs before computing the empirical quantile."""
        if (
            X.ndim < 2
            or mask.ndim != 2
            or mask.shape[0] != X.shape[-2]
            or mask.dtype != torch.bool
            or mask.device != X.device
            or not mask.any(-1).all()
        ):
            raise ValueError("Expected a boolean paid mask aligned with candidate rows")
        values = self.scenarios(X, mask)
        if (
            values.ndim != X.ndim + 1
            or values.shape[1:] != (*X.shape[:-1], mask.shape[-1])
            or not len(values)
            or values.dtype != X.dtype
            or values.device != X.device
        ):
            raise ValueError("Cost scenarios must align with candidates and outputs")
        selected = values[..., mask]
        if not torch.isfinite(selected).all() or (selected <= 0).any():
            raise ValueError("Selected scenario costs must be finite and positive")
        totals = torch.where(mask, values, 0.0).sum(dim=(-2, -1))
        expected = totals.mean(dim=0)
        rank = math.ceil(self.confidence * len(totals)) - 1
        quantile = totals.sort(dim=0).values[rank]
        reservation = torch.maximum(expected, quantile)
        return TemporalCostEstimate(expected=expected, reservation=reservation)
