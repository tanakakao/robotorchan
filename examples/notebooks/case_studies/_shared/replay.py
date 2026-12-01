"""Bookkeeping for single-row evaluations against a finite offline catalog."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import torch
from torch import Tensor


class FiniteReplay:
    """Reveal one candidate's outcome per evaluation and track the remaining budget."""

    def __init__(self, inputs: Tensor, evaluate: Callable[[int], float], budget: int) -> None:
        if not 1 <= budget <= len(inputs):
            raise ValueError("Budget must be between 1 and the number of candidates.")
        self.inputs = inputs
        self.evaluate = evaluate
        self.budget = budget
        self._seen = torch.zeros(len(inputs), dtype=torch.bool, device=inputs.device)
        self._history: dict[int, float] = {}

    @property
    def remaining_ids(self) -> Tensor:
        return (~self._seen).nonzero(as_tuple=True)[0]

    @property
    def training_data(self) -> tuple[Tensor, Tensor]:
        # Preserve evaluation order, which can affect numerical fitting.
        ids = list(self._history)
        y = self.inputs.new_tensor(list(self._history.values())).reshape(-1, 1)
        return self.inputs[ids], y

    def observe(self, candidate_id: int) -> float:
        if type(candidate_id) is not int or not 0 <= candidate_id < len(self.inputs):
            raise ValueError("Candidate ID is outside the catalog.")
        if self._seen[candidate_id]:
            raise ValueError("Candidate has already been evaluated.")
        if len(self._history) >= self.budget:
            raise ValueError("Evaluation budget is exhausted.")
        value = self.evaluate(candidate_id)
        self._history[candidate_id] = value
        self._seen[candidate_id] = True
        return value

    def history(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "evaluations": range(1, len(self._history) + 1),
                "candidate_id": list(self._history),
                "value": list(self._history.values()),
            }
        )


def best_candidate(ids: Tensor, scores: Tensor) -> int:
    """Map the largest finite score to its original catalog ID."""
    if scores.shape != ids.shape or scores.ndim != 1 or not scores.numel():
        raise ValueError("Expected one score per available candidate.")
    if not scores.isfinite().all():
        raise ValueError("Candidate scores must be finite.")
    return ids[scores.argmax()].item()
