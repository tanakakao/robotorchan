"""Stateless stopping predicates for scalar Study optimization."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

from robotorchan.study.trial import Trial, TrialState

if TYPE_CHECKING:
    from robotorchan.study.study import Study


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(value)


def _completed(study):
    return [
        t.value
        for t in study.trials
        if t.state is TrialState.COMPLETE and t.value is not None
    ]


@dataclass(frozen=True)
class TargetStopping:
    """Stop when the best completed objective reaches the target."""

    target: float

    def __post_init__(self):
        if not _finite(self.target):
            raise ValueError("target must be finite.")

    def __call__(self, study: Study, trial: Trial) -> bool:
        values = _completed(study)
        if not values:
            return False
        if study.direction == "maximize":
            return max(values) >= self.target
        return min(values) <= self.target


@dataclass(frozen=True)
class PatienceStopping:
    """Stop after patience completed observations without sufficient improvement.

    Improvement must exceed min_delta relative to the last significant best.
    History includes restored observations; failed trials do not consume patience.
    """

    patience: int
    min_delta: float = 0.0

    def __post_init__(self):
        if type(self.patience) is not int or self.patience < 1:
            raise ValueError("patience must be a positive integer.")
        if not _finite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative.")

    def __call__(self, study: Study, trial: Trial) -> bool:
        values = _completed(study)
        if not values:
            return False
        sign = 1 if study.direction == "maximize" else -1
        best = sign * values[0]
        stale = 0
        for value in values[1:]:
            if sign * value - best > self.min_delta:
                best = sign * value
                stale = 0
            else:
                stale += 1
        return stale >= self.patience
