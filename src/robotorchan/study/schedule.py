"""Completed-observation acquisition schedules for scalar Study."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from types import MappingProxyType
from typing import Any

from robotorchan.acquisition.factory import get_acquisition_constructor
from robotorchan.optim.capabilities import OPTIMIZER_CAPABILITIES
from robotorchan.optim.factory import create_optimizer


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


@dataclass(frozen=True)
class ModelStage:
    """Replace model and constructor kwargs at a completed-observation threshold."""

    start_trial: int
    model: str | Callable[..., Any]
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.start_trial) is not int or self.start_trial < 0:
            raise ValueError("start_trial must be a nonnegative integer.")
        model = self.model
        if isinstance(model, str):
            model = import_module("robotorchan.models").get_model_constructor(model)
        if not callable(model):
            raise TypeError("model must be a registered name or callable.")
        if not isinstance(self.kwargs, Mapping):
            raise TypeError("kwargs must be a mapping.")
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "kwargs", MappingProxyType(dict(self.kwargs)))


@dataclass(frozen=True)
class OptimizerStage:
    """Replace a named dispatcher backend and its options."""

    start_trial: int
    optimizer: str
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.start_trial) is not int or self.start_trial < 0:
            raise ValueError("start_trial must be a nonnegative integer.")
        if (
            not isinstance(self.optimizer, str)
            or self.optimizer.lower() not in OPTIMIZER_CAPABILITIES
        ):
            raise ValueError("optimizer must be a named dispatcher backend.")
        if not isinstance(self.kwargs, Mapping):
            raise TypeError("kwargs must be a mapping.")
        create_optimizer(self.optimizer, **self.kwargs)
        object.__setattr__(self, "kwargs", MappingProxyType(dict(self.kwargs)))


@dataclass(frozen=True)
class ModelSchedule:
    """Ordered model stages."""

    stages: tuple[ModelStage, ...]

    def __post_init__(self) -> None:
        stages = tuple(self.stages)
        if not stages or not all(isinstance(s, ModelStage) for s in stages):
            raise ValueError("stages must contain ModelStage objects.")
        starts = [s.start_trial for s in stages]
        if starts != sorted(set(starts)):
            raise ValueError("Stage thresholds must be strictly increasing.")
        object.__setattr__(self, "stages", stages)

    def resolve(self, n_completed: int) -> ModelStage | None:
        if type(n_completed) is not int or n_completed < 0:
            raise ValueError("n_completed must be a nonnegative integer.")
        return next((s for s in reversed(self.stages) if s.start_trial <= n_completed), None)


@dataclass(frozen=True)
class OptimizerSchedule:
    """Ordered optimizer stages."""

    stages: tuple[OptimizerStage, ...]

    def __post_init__(self) -> None:
        stages = tuple(self.stages)
        if not stages or not all(isinstance(s, OptimizerStage) for s in stages):
            raise ValueError("stages must contain OptimizerStage objects.")
        starts = [s.start_trial for s in stages]
        if starts != sorted(set(starts)):
            raise ValueError("Stage thresholds must be strictly increasing.")
        object.__setattr__(self, "stages", stages)

    def resolve(self, n_completed: int) -> OptimizerStage | None:
        if type(n_completed) is not int or n_completed < 0:
            raise ValueError("n_completed must be a nonnegative integer.")
        return next((s for s in reversed(self.stages) if s.start_trial <= n_completed), None)
