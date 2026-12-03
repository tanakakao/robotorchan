"""Deadline-aware information value of independently arriving observations."""

import math
from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor

from robotorchan.acquisition.decoupled import qDecoupledExpectedPredictiveInformationGain
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory


class TemporalDecoupledInformationGain(AcquisitionFunction):
    """Conditional predictive information available by a terminal deadline.

    Candidate arrival callbacks return absolute clocks with shape [..., q, m].
    Late outputs contribute no information but remain part of the paid mask.
    Pending arrival times must be known scheduling estimates, not hidden labels.
    Each output contributes its own conditional EPIG under independent GPs.
    """

    def __init__(
        self,
        information: qDecoupledExpectedPredictiveInformationGain,
        history: TemporalEvaluationHistory,
        *,
        decision_time: float,
        deadline: float,
        arrival: Callable[[Tensor], Tensor],
    ) -> None:
        super().__init__(model=information.model)
        if (
            not math.isfinite(decision_time)
            or not math.isfinite(deadline)
            or deadline < decision_time
            or history.Y.shape[1] != self.model.num_outputs
        ):
            raise ValueError("Invalid decision clock, deadline or history")
        self.information = information
        self.arrival = arrival
        self.decision_time = decision_time
        self.deadline = deadline
        self.time_dim = history.time_dim
        self.register_buffer("X_evaluation_mask", information.X_evaluation_mask.clone())
        pending_mask = (
            history.mask
            & ~history.resolved(decision_time)
            & (history.start_times <= decision_time)[:, None]
            & (history.arrival_times <= deadline)
        )
        rows = pending_mask.any(-1)
        self.register_buffer("pending_inputs", history.X[rows].clone())
        self.register_buffer("pending_mask", pending_mask[rows].clone())
        self.X_pending = None

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        mask = self.X_evaluation_mask
        if (
            mask.shape != (X.shape[-2], self.model.num_outputs)
            or mask.dtype != torch.bool
            or mask.device != X.device
            or not mask.any(-1).all()
        ):
            raise ValueError("Invalid candidate evaluation mask")
        arrivals = self.arrival(X)
        if (
            arrivals.shape != (*X.shape[:-1], self.model.num_outputs)
            or arrivals.dtype != X.dtype
            or arrivals.device != X.device
            or not torch.isfinite(arrivals).all()
            or (arrivals < X[..., self.time_dim, None]).any()
            or (X[..., self.time_dim] < self.decision_time).any()
        ):
            raise ValueError("Invalid candidate arrival clocks")
        flat = X.reshape(-1, X.shape[-2], X.shape[-1])
        timely = (mask & (arrivals <= self.deadline)).reshape(-1, *mask.shape)
        results = []
        for candidate, available in zip(flat, timely, strict=True):
            result = candidate.sum() * 0
            for j, component in enumerate(self.information.components):
                if not available[:, j].any():
                    continue
                selected = candidate[available[:, j]].unsqueeze(0)
                pending = self.pending_inputs[self.pending_mask[:, j]].to(X).unsqueeze(0)
                if pending.shape[-2]:
                    joint = torch.cat((pending, selected), dim=-2)
                    gain = component(joint) - component(pending)
                else:
                    gain = component(selected)
                result = result + self.information.output_weights[j] * gain.reshape(())
            results.append(result)
        return torch.stack(results).reshape(X.shape[:-2])
