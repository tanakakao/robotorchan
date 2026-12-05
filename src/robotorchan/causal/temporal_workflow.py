"""In-memory asynchronous batch history and budget for temporal interventions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from types import MappingProxyType
from typing import Any

from robotorchan.causal.data import CausalObservation
from robotorchan.causal.graph import CausalGraph
from robotorchan.causal.intervention import HardIntervention
from robotorchan.causal.temporal import TemporalCausalObservation, TemporalGPStructuralCausalModel
from robotorchan.causal.temporal_proposal import (
    TemporalCausalProposal,
    propose_temporal_causal_batch,
)
from robotorchan.workflow.cost_budget import CostBudget


@dataclass(frozen=True)
class TemporalCausalBatch:
    """An issued batch and its eventual complete measurements."""

    number: int
    proposal: TemporalCausalProposal
    decision_time: float
    context: Mapping[str, float]
    arrival_time: float | None = None
    observations: tuple[TemporalCausalObservation, ...] = ()
    actual_cost: float | None = None
    failed: bool = False

    @property
    def pending(self) -> bool:
        return self.arrival_time is None


class TemporalCausalSession:
    """Explicit clock-driven, batch-level ask/tell with a shared budget.

    Each batch settles together, including correlated scenario costs. A new
    ask refits only arrived records. Pending improvement is restricted to
    batches sharing evaluation time and context. Other outstanding batches
    still reserve budget. No persistent storage or concurrent writers.
    """

    def __init__(
        self,
        graph: CausalGraph,
        outcome: str,
        history: Sequence[TemporalCausalObservation],
        *,
        budget: CostBudget,
        model_options: Mapping[str, Any] | None = None,
    ) -> None:
        if outcome not in graph.nodes:
            raise ValueError("Outcome must belong to the graph")
        if not isinstance(budget, CostBudget):
            raise TypeError("Expected a CostBudget")
        self.graph = graph
        self.outcome = outcome
        self.history = tuple(history)
        self.budget = budget
        self.model_options = dict(model_options or {})
        self._batches: dict[int, TemporalCausalBatch] = {}
        self._clock = float("-inf")

    @property
    def batches(self) -> tuple[TemporalCausalBatch, ...]:
        return tuple(self._batches.values())

    def _check_clock(self, clock: float) -> None:
        if not isfinite(clock) or clock < self._clock:
            raise ValueError("Session clocks must be finite and nondecreasing")

    def arrived(self, decision_time: float) -> tuple[TemporalCausalObservation, ...]:
        self._check_clock(decision_time)
        history = (*self.history, *(r for batch in self.batches for r in batch.observations))
        return tuple(record for record in history if record.arrival_time <= decision_time)

    def ask(
        self,
        intervention_sets: Sequence[Sequence[str]],
        bounds: Mapping[str, tuple[float, float]],
        *,
        decision_time: float,
        target_time: float,
        best_f: float,
        context: Mapping[str, float] | None = None,
        fit_options: dict[str, Any] | None = None,
        **proposal_options: Any,
    ) -> TemporalCausalBatch:
        self._check_clock(decision_time)
        if not isfinite(target_time) or target_time < decision_time:
            raise ValueError("Target time must not precede decision time")
        if self.budget.exhausted:
            raise ValueError("Insufficient evaluation budget")
        fixed = dict(context or {})
        pending = tuple(
            intervention
            for batch in self.batches
            if batch.pending
            and batch.proposal.target_time == target_time
            and batch.context == fixed
            for intervention in batch.proposal.interventions
        )
        model = TemporalGPStructuralCausalModel(
            self.graph,
            self.arrived(decision_time),
            decision_time=decision_time,
            **self.model_options,
        )
        model.fit(optimizer_kwargs=fit_options)
        proposal = propose_temporal_causal_batch(
            model,
            intervention_sets,
            bounds,
            outcome=self.outcome,
            target_time=target_time,
            best_f=best_f,
            context=fixed,
            budget=self.budget.remaining,
            pending_interventions=pending,
            **proposal_options,
        )
        number = len(self._batches)
        reservation = proposal.reservation_cost
        if reservation is None:
            reservation = proposal.total_cost
        batch = TemporalCausalBatch(number, proposal, decision_time, MappingProxyType(fixed))
        self.budget.reserve(self._reservation_id(number), reservation)
        self._batches[number] = batch
        self._clock = decision_time
        return batch

    def _reservation_id(self, number: int) -> str:
        return f"temporal-causal:{number}"

    def tell(
        self,
        number: int,
        measurements: Sequence[Mapping[str, float]] | None,
        *,
        arrival_time: float,
        actual_cost: float,
    ) -> TemporalCausalBatch:
        """Settle a complete batch or a failed batch with no measurements.

        Actual costs, including overruns, are charged even for failures.
        All measurement validation precedes mutation of budget and history.
        """
        self._check_clock(arrival_time)
        batch = self._batches[number]
        if not batch.pending:
            raise ValueError("Batch is already settled")
        if arrival_time < batch.proposal.target_time:
            raise ValueError("Arrival cannot precede evaluation")
        if not isfinite(actual_cost) or actual_cost < 0:
            raise ValueError("Actual cost must be finite and nonnegative")
        observations = []
        if measurements is not None:
            if len(measurements) != len(batch.proposal.interventions):
                raise ValueError("Measurements must match the issued batch")
            for intervention, values in zip(
                batch.proposal.interventions, measurements, strict=True
            ):
                merged = {**intervention.values, **batch.context, **values}
                if self.outcome not in merged or set(merged) - set(self.graph.nodes):
                    raise ValueError("Measurements must include outcome and known nodes")
                if any(merged[node] != value for node, value in batch.context.items()):
                    raise ValueError("Measurements disagree with fixed context")
                record = CausalObservation(merged, intervention)
                observations.append(
                    TemporalCausalObservation(record, batch.proposal.target_time, arrival_time)
                )
        updated = replace(
            batch,
            arrival_time=arrival_time,
            observations=tuple(observations),
            actual_cost=actual_cost,
            failed=measurements is None,
        )
        self.budget.settle(self._reservation_id(number), actual_cost)
        self._batches[number] = updated
        self._clock = arrival_time
        return updated
