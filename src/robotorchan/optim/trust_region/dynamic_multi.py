"""Arrival-aware state management for multiple dynamic trust regions."""

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from robotorchan.optim.trust_region.dynamic import update_dynamic_trust_region
from robotorchan.optim.trust_region.turbo import TuRBOState, restart_turbo_state


@dataclass(frozen=True)
class DynamicRegionReservation:
    """One proposed region-local batch with a frozen target-time reference."""

    region_index: int
    generation: int
    decision_time: float
    evaluation_time: float
    reference_value: float
    batch_size: int


@dataclass(frozen=True)
class DynamicMultiRegionState:
    """Independent region counters and outstanding proposal identities.

    Reservation IDs are unique over the lifetime of this state. Completion
    must occur in chronological arrival order. Old-generation results are
    consumed but do not alter the restarted region. This object manages
    counters only; a caller owns observations, model fitting and geometry.
    """

    regions: tuple[TuRBOState, ...]
    restart_lengths: tuple[float, ...]
    pending: tuple[tuple[str, DynamicRegionReservation], ...] = ()
    completed: tuple[str, ...] = ()
    clock: float | None = None

    def __post_init__(self) -> None:
        if not self.regions or len(self.regions) != len(self.restart_lengths):
            raise ValueError("Expected aligned regions and restart lengths")
        if len({region.dim for region in self.regions}) != 1:
            raise ValueError("Regions must share a continuous decision dimension")
        for region, length in zip(self.regions, self.restart_lengths, strict=True):
            if region.restart_triggered or not (
                region.length_min <= length <= region.length_max and math.isfinite(length)
            ):
                raise ValueError("Expected active regions and legal restart lengths")
        if self.clock is not None and not math.isfinite(self.clock):
            raise ValueError("Clock must be finite")

    def reserve(
        self,
        proposal_id: str,
        *,
        region_index: int,
        decision_time: float,
        evaluation_time: float,
        reference_value: float,
    ) -> "DynamicMultiRegionState":
        """Record a region-local batch without reading any future outcome."""
        if not isinstance(proposal_id, str) or not proposal_id:
            raise ValueError("Expected nonempty proposal ID")
        if proposal_id in dict(self.pending) or proposal_id in self.completed:
            raise ValueError("Proposal ID has already been used")
        if type(region_index) is not int or not 0 <= region_index < len(self.regions):
            raise ValueError("Invalid region index")
        if (
            not all(math.isfinite(v) for v in (decision_time, evaluation_time, reference_value))
            or evaluation_time < decision_time
            or (self.clock is not None and decision_time < self.clock)
        ):
            raise ValueError("Invalid proposal clocks or reference")
        region = self.regions[region_index]
        reservation = DynamicRegionReservation(
            region_index,
            region.restart_count,
            decision_time,
            evaluation_time,
            reference_value,
            region.batch_size,
        )
        return replace(
            self,
            pending=(*self.pending, (proposal_id, reservation)),
            clock=decision_time,
        )

    def complete(
        self,
        proposal_id: str,
        values: Tensor,
        *,
        arrival_time: float,
        maximize: bool = True,
        relative_improvement: float = 1e-3,
    ) -> "DynamicMultiRegionState":
        """Consume exactly one resolved batch and update only its own region."""
        reservation = dict(self.pending).get(proposal_id)
        if reservation is None:
            raise ValueError("Unknown or already completed proposal")
        if (
            not math.isfinite(arrival_time)
            or arrival_time < reservation.evaluation_time
            or (self.clock is not None and arrival_time < self.clock)
        ):
            raise ValueError("Arrival must follow evaluation and the state clock")
        if (
            values.shape not in ((reservation.batch_size,), (reservation.batch_size, 1))
            or not values.is_floating_point()
            or not torch.isfinite(values).all()
            or not math.isfinite(relative_improvement)
            or relative_improvement < 0
        ):
            raise ValueError("Expected finite scalar outcomes and improvement tolerance")
        regions = list(self.regions)
        index = reservation.region_index
        region = regions[index]
        if reservation.generation == region.restart_count:
            regions[index] = update_dynamic_trust_region(
                region,
                values,
                reference_value=reservation.reference_value,
                maximize=maximize,
                relative_improvement=relative_improvement,
                restart_length=self.restart_lengths[index],
            )
        return replace(
            self,
            regions=tuple(regions),
            pending=tuple((key, item) for key, item in self.pending if key != proposal_id),
            completed=(*self.completed, proposal_id),
            clock=arrival_time,
        )


    def restart_region(self, region_index: int) -> "DynamicMultiRegionState":
        """Force a new generation while retaining outstanding reservations."""
        if type(region_index) is not int or not 0 <= region_index < len(self.regions):
            raise ValueError("Invalid region index")
        regions = list(self.regions)
        regions[region_index] = restart_turbo_state(
            replace(regions[region_index], restart_triggered=True),
            length=self.restart_lengths[region_index],
        )
        return replace(self, regions=tuple(regions))
