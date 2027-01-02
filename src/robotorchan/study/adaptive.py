"""History-driven acquisition selection in maximization coordinates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Any

from torch import Tensor

from robotorchan.study.schedule import AcquisitionStage


@dataclass(frozen=True)
class StagnationCondition:
    """Detect insufficient best-objective improvement over a trailing window."""

    patience: int
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        if type(self.patience) is not int or self.patience < 1:
            raise ValueError("patience must be a positive integer.")
        if not isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative.")

    def __call__(self, model: Any, train_x: Tensor, train_y: Tensor, q: int) -> bool:
        if len(train_y) <= self.patience:
            return False
        previous = train_y[: -self.patience].max()
        return bool(train_y.max() - previous <= self.min_delta)


@dataclass(frozen=True)
class AdaptiveAcquisitionRule:
    """Override the fixed schedule when a predicate matches."""

    condition: Callable[[Any, Tensor, Tensor, int], bool]
    stage: AcquisitionStage

    def __post_init__(self) -> None:
        if not callable(self.condition):
            raise TypeError("condition must be callable.")
        if not isinstance(self.stage, AcquisitionStage):
            raise TypeError("stage must be an AcquisitionStage.")


@dataclass(frozen=True)
class AdaptiveAcquisitionSchedule:
    """Evaluate rules in priority order; first match wins."""

    rules: tuple[AdaptiveAcquisitionRule, ...]

    def __post_init__(self) -> None:
        rules = tuple(self.rules)
        if not rules or not all(isinstance(r, AdaptiveAcquisitionRule) for r in rules):
            raise ValueError("rules must contain AdaptiveAcquisitionRule objects.")
        object.__setattr__(self, "rules", rules)

    def resolve(
        self, model: Any, train_x: Tensor, train_y: Tensor, *, q: int
    ) -> AcquisitionStage | None:
        """Resolve against the current fitted observations and model."""
        for rule in self.rules:
            if len(train_y) >= rule.stage.start_trial and rule.condition(
                model, train_x, train_y, q
            ):
                return rule.stage
        return None
