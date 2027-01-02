"""History-driven acquisition selection in maximization coordinates."""

from __future__ import annotations

from collections.abc import Callable, Mapping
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


@dataclass(frozen=True, init=False)
class AdaptiveAcquisitionRule:
    """Override the fixed schedule when a predicate matches."""

    condition: Callable[[Any, Tensor, Tensor, int], bool]
    stage: AcquisitionStage

    def __init__(
        self,
        condition: Callable[[Any, Tensor, Tensor, int], bool],
        stage: AcquisitionStage | None = None,
        *,
        acquisition: str | Callable[..., Any] | None = None,
        start_trial: int | None = None,
        acquisition_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not callable(condition):
            raise TypeError("condition must be callable.")
        if stage is not None:
            if not isinstance(stage, AcquisitionStage):
                raise TypeError("stage must be an AcquisitionStage.")
            if acquisition is not None or start_trial is not None or acquisition_kwargs is not None:
                raise ValueError("Specify stage or direct acquisition arguments, not both.")
        else:
            if acquisition is None:
                raise ValueError("acquisition is required when stage is omitted.")
            stage = AcquisitionStage(
                0 if start_trial is None else start_trial,
                acquisition,
                {} if acquisition_kwargs is None else acquisition_kwargs,
            )
        object.__setattr__(self, "condition", condition)
        object.__setattr__(self, "stage", stage)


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
            if len(train_y) < rule.stage.start_trial:
                continue
            if rule.condition(model, train_x, train_y, q):
                return rule.stage
        return None
