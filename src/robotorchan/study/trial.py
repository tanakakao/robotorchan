"""Trial records and lifecycle states for experiment tracking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from types import MappingProxyType


class TrialState(StrEnum):
    """Lifecycle states of an experiment trial."""

    WAITING = "WAITING"
    RUNNING = "RUNNING"
    COMPLETE = "COMPLETE"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class Trial:
    """Immutable snapshot of one trial; updates are managed by Study."""

    number: int
    params: Mapping[str, float]
    state: TrialState = TrialState.WAITING
    value: float | None = None
    evaluation_mask: tuple[str, ...] = ()
    observations: Mapping[str, float] = field(default_factory=dict)

    actual_costs: Mapping[str, float] = field(default_factory=dict)
    decision_time: float | None = None
    evaluation_time: float | None = None
    available_time: float | None = None
    output_available_times: Mapping[str, float] = field(default_factory=dict)

    batch_id: int | None = None
    batch_index: int | None = None
    batch_size: int | None = None

    generation: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        generation = dict(self.generation)
        if any(
            not isinstance(k, str) or not isinstance(v, str) or not k or not v
            for k, v in generation.items()
        ):
            raise ValueError("Generation metadata must contain nonempty strings.")
        object.__setattr__(self, "generation", MappingProxyType(generation))
        batch = (self.batch_id, self.batch_index, self.batch_size)
        if any(v is not None for v in batch):
            if any(type(v) is not int or v < 0 for v in batch):
                raise ValueError("Batch metadata must contain three nonnegative integers.")
            if self.batch_index >= self.batch_size:
                raise ValueError("Batch index must be smaller than batch size.")
        clocks = (self.decision_time, self.evaluation_time, self.available_time)
        if any(
            t is not None
            and (isinstance(t, bool) or not isinstance(t, (int, float)) or not isfinite(t))
            for t in clocks
        ):
            raise ValueError("Trial times must be finite numbers.")
        if (self.decision_time is None) != (self.evaluation_time is None):
            raise ValueError("Decision and evaluation times must be supplied together.")
        if self.decision_time is not None and self.evaluation_time < self.decision_time:
            raise ValueError("Evaluation time must not precede decision time.")
        if self.available_time is not None and (
            self.evaluation_time is None
            or self.available_time < self.evaluation_time
            or self.state is not TrialState.COMPLETE
        ):
            raise ValueError("Availability requires a completed evaluation and valid time.")
        if self.number < 0:
            raise ValueError("Trial number must be non-negative.")
        params = dict(self.params)
        if any(not isinstance(name, str) or not name for name in params):
            raise ValueError("Parameter names must be nonempty strings.")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value)
            for value in params.values()
        ):
            raise ValueError("Parameter values must be finite numbers.")
        object.__setattr__(self, "params", MappingProxyType(params))
        observations = dict(self.observations)
        mask = tuple(self.evaluation_mask)
        if len(set(mask)) != len(mask) or any(not isinstance(n, str) or not n for n in mask):
            raise ValueError("Evaluation outputs must be unique nonempty names.")
        if not set(observations).issubset(mask) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
            for v in observations.values()
        ):
            raise ValueError("Observations must be finite numeric values for selected outputs.")
        object.__setattr__(self, "evaluation_mask", mask)
        object.__setattr__(self, "observations", MappingProxyType(observations))
        arrivals = dict(self.output_available_times)
        if self.evaluation_time is None:
            if arrivals:
                raise ValueError("Output arrival times require a timed trial.")
        elif set(arrivals) != set(observations) or any(
            isinstance(t, bool)
            or not isinstance(t, (int, float))
            or not isfinite(t)
            or t < self.evaluation_time
            for t in arrivals.values()
        ):
            raise ValueError("Each timed observation requires a valid output arrival time.")
        if mask and self.available_time is not None:
            raise ValueError("Decoupled trials use output-specific arrival times.")
        if (
            not mask
            and self.evaluation_time is not None
            and self.state is TrialState.COMPLETE
            and self.available_time is None
        ):
            raise ValueError("Timed trials require an explicit availability time.")
        object.__setattr__(self, "output_available_times", MappingProxyType(arrivals))
        costs = dict(self.actual_costs)
        if not set(costs).issubset(mask) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or v < 0
            for v in costs.values()
        ):
            raise ValueError("Actual costs must be finite nonnegative selected-output costs.")
        if self.state is TrialState.WAITING and costs:
            raise ValueError("Waiting trials cannot contain actual costs.")
        if self.state is TrialState.RUNNING and not set(costs).issubset(observations):
            raise ValueError("Running trials can record costs only for observed outputs.")
        object.__setattr__(self, "actual_costs", MappingProxyType(costs))
        if mask:
            if self.value is not None:
                raise ValueError("Decoupled trials cannot contain a scalar value.")
            if self.state is TrialState.WAITING and observations:
                raise ValueError("Waiting trials cannot contain observations.")
            if self.state is TrialState.COMPLETE and set(observations) != set(mask):
                raise ValueError("Completed trials require every selected output.")
            if self.state is TrialState.RUNNING and set(observations) == set(mask):
                raise ValueError("Fully observed trials must be completed.")
            return
        if self.state is TrialState.COMPLETE:
            if self.value is None or not isfinite(self.value):
                raise ValueError("Completed trials require a finite observation.")
        elif self.value is not None:
            raise ValueError("Only completed trials may contain an observation.")
