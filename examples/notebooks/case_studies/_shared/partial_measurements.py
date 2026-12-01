"""Keep masked measurements and cost accounting consistent during a finite replay."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite

import torch

from robotorchan.workflow.cost_budget import CostBudget


class PartialMeasurements:
    """Store only the measured values and permit follow-up on previously unmeasured outputs."""

    def __init__(
        self,
        template: torch.Tensor,
        costs: tuple[int, ...],
        budget: int,
        measure: Callable[[int, tuple[bool, ...]], tuple[float, ...]],
    ) -> None:
        if template.ndim != 2 or template.shape[1] != len(costs):
            raise ValueError("Provide one measurement cost per output.")
        if any(type(cost) is not int or cost <= 0 for cost in costs):
            raise ValueError("Measurement costs must be positive integers.")
        self.values = torch.full_like(template, torch.nan)
        self.costs = costs
        self.ledger = CostBudget(budget)
        self._measure = measure
        self.history: list[dict] = []

    @property
    def seen(self) -> torch.Tensor:
        return self.values.isfinite()

    def observe(self, candidate_id: int, mask: tuple[bool, ...]) -> tuple[float, ...]:
        """Request only the selected outputs and charge their cost after validation."""
        if type(candidate_id) is not int or not 0 <= candidate_id < len(self.values):
            raise ValueError("Candidate ID is outside the catalog.")
        if len(mask) != len(self.costs) or any(type(flag) is not bool for flag in mask):
            raise ValueError("Use one boolean per output in the evaluation mask.")
        if not any(mask):
            raise ValueError("Select at least one output to measure.")
        selected = torch.tensor(mask, device=self.values.device)
        if self.seen[candidate_id, selected].any():
            raise ValueError("An output for this condition has already been measured.")
        charge = sum(cost for cost, flag in zip(self.costs, mask, strict=True) if flag)
        if not self.ledger.can_afford(charge):
            raise ValueError("Insufficient measurement budget.")

        values = self._measure(candidate_id, mask)
        if len(values) != sum(mask) or not all(map(isfinite, values)):
            raise ValueError("Expected one finite value per selected output.")
        measured = self.values.new_tensor(values)
        if not measured.isfinite().all():
            raise ValueError("Measurement exceeds the replay's numeric range.")
        self.values[candidate_id, selected] = measured
        self.ledger.record(charge)
        self.history.append(
            dict(
                id=candidate_id,
                mask=mask,
                values=[
                    float(value) if flag else None
                    for flag, value in zip(mask, self.values[candidate_id].tolist(), strict=True)
                ],
                charge=charge,
                spent=int(self.ledger.spent),
            )
        )
        return values
