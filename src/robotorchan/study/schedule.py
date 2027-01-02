"""Completed-observation acquisition schedules for scalar Study."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from robotorchan.acquisition.factory import get_acquisition_constructor


@dataclass(frozen=True)
class AcquisitionStage:
    """Replace acquisition and kwargs once start_trial observations are complete."""

    start_trial: int
    acquisition: str | Callable[..., Any]
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.start_trial) is not int or self.start_trial < 0:
            raise ValueError("start_trial must be a nonnegative integer.")
        acquisition = self.acquisition
        if isinstance(acquisition, str):
            acquisition = get_acquisition_constructor(acquisition)
        if not callable(acquisition):
            raise TypeError("acquisition must be a registered name or callable.")
        if not isinstance(self.kwargs, Mapping):
            raise TypeError("kwargs must be a mapping.")
        object.__setattr__(self, "acquisition", acquisition)
        object.__setattr__(self, "kwargs", MappingProxyType(dict(self.kwargs)))


@dataclass(frozen=True)
class AcquisitionSchedule:
    """Select the latest stage whose threshold has been reached."""

    stages: tuple[AcquisitionStage, ...]

    def __post_init__(self) -> None:
        stages = tuple(self.stages)
        if not stages or not all(isinstance(s, AcquisitionStage) for s in stages):
            raise ValueError("stages must contain AcquisitionStage objects.")
        starts = [s.start_trial for s in stages]
        if starts != sorted(set(starts)):
            raise ValueError("Stage thresholds must be strictly increasing.")
        object.__setattr__(self, "stages", stages)

    def resolve(self, n_completed: int) -> AcquisitionStage | None:
        """Return the active stage, or None for the default acquisition."""
        if type(n_completed) is not int or n_completed < 0:
            raise ValueError("n_completed must be a nonnegative integer.")
        return next((s for s in reversed(self.stages) if s.start_trial <= n_completed), None)
