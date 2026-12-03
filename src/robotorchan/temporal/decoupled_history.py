"""Output-specific observation clocks for decoupled temporal experiments."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TemporalEvaluationHistory:
    """Archive of evaluation rows with independently arriving outcomes.

    The input time coordinate represents evaluation completion. Unselected
    outputs may contain NaN placeholders. Selected but unresolved outcomes
    are never returned by resolved(). Costs are per selected output.
    """

    X: Tensor
    Y: Tensor
    mask: Tensor
    start_times: Tensor
    end_times: Tensor
    arrival_times: Tensor
    costs: Tensor
    time_dim: int = 0
    fidelity_dim: int | None = None
    output_fidelities: Tensor | None = None

    def __post_init__(self) -> None:
        X, Y, mask = self.X, self.Y, self.mask
        if (
            X.ndim != 2
            or not X.is_floating_point()
            or not torch.isfinite(X).all()
            or Y.ndim != 2
            or Y.shape[0] != len(X)
            or Y.shape[1] < 1
            or mask.shape != Y.shape
            or mask.dtype != torch.bool
            or mask.device != X.device
            or not mask.any(-1).all()
            or type(self.time_dim) is not int
            or not 0 <= self.time_dim < X.shape[-1]
        ):
            raise ValueError("Invalid temporal evaluation archive")
        for value in (Y, self.start_times, self.end_times, self.arrival_times, self.costs):
            if value.dtype != X.dtype or value.device != X.device:
                raise ValueError("Archive tensors must share floating dtype and device")
        if (
            self.start_times.shape != (len(X),)
            or self.end_times.shape != (len(X),)
            or self.arrival_times.shape != Y.shape
            or self.costs.shape != Y.shape
            or not torch.isfinite(self.start_times).all()
            or not torch.isfinite(self.end_times).all()
            or (self.start_times > self.end_times).any()
            or not torch.equal(X[:, self.time_dim], self.end_times)
        ):
            raise ValueError("Invalid evaluation start or completion clocks")
        arrivals = self.arrival_times[mask]
        if (
            not torch.isfinite(arrivals).all()
            or (arrivals < self.end_times[:, None].expand_as(Y)[mask]).any()
            or not torch.isfinite(self.costs).all()
            or (self.costs[mask] <= 0).any()
            or (self.costs[~mask] != 0).any()
        ):
            raise ValueError("Invalid selected arrival times or output costs")

        if self.output_fidelities is None:
            if self.fidelity_dim is not None:
                raise ValueError("A fidelity dimension requires output fidelities")
        elif (
            type(self.fidelity_dim) is not int
            or not 0 <= self.fidelity_dim < X.shape[-1]
            or self.fidelity_dim == self.time_dim
            or self.output_fidelities.shape != Y.shape
            or self.output_fidelities.dtype != X.dtype
            or self.output_fidelities.device != X.device
            or not torch.isfinite(self.output_fidelities[mask]).all()
            or (self.output_fidelities[mask] < 0).any()
            or (self.output_fidelities[mask] > 1).any()
        ):
            raise ValueError("Invalid output-specific fidelities")

    def output_inputs(self, output: int, rows: Tensor) -> Tensor:
        """Return actual input coordinates for one output and selected rows."""
        if type(output) is not int or not 0 <= output < self.Y.shape[1]:
            raise ValueError("Invalid output index")
        X = self.X[rows].clone()
        if self.output_fidelities is not None:
            X[:, self.fidelity_dim] = self.output_fidelities[rows, output]
        return X

    def expanded_inputs(self, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Represent output-specific observations by one-hot masked rows.

        Common-input archives retain their original rows. Expanded rows
        preserve every selected output's actual fidelity coordinate.
        """
        if mask.shape != self.mask.shape or mask.dtype != torch.bool:
            raise ValueError("Expected an aligned boolean mask")
        if mask.device != self.X.device or (mask & ~self.mask).any():
            raise ValueError("Mask must select archived evaluations")
        if self.output_fidelities is None:
            rows = mask.any(-1)
            return self.X[rows], mask[rows]
        rows, outputs = torch.where(mask)
        X = self.X[rows].clone()
        X[:, self.fidelity_dim] = self.output_fidelities[rows, outputs]
        expanded = torch.zeros(
            (len(rows), self.Y.shape[1]), dtype=torch.bool, device=self.X.device
        )
        expanded[torch.arange(len(rows), device=self.X.device), outputs] = True
        return X, expanded

    def resolved(self, decision_time: float) -> Tensor:
        """Return an output-wise mask of measurements available at the clock."""
        if not math.isfinite(decision_time):
            raise ValueError("Decision time must be finite")
        return self.mask & (self.arrival_times <= decision_time)

    def pending(self, decision_time: float) -> tuple[Tensor, Tensor]:
        """Return launched rows and only their unresolved selected outputs."""
        unresolved = self.mask & ~self.resolved(decision_time)
        unresolved = unresolved & (self.start_times <= decision_time)[:, None]
        return self.expanded_inputs(unresolved)

    def training_data(self, output: int, decision_time: float) -> tuple[Tensor, Tensor]:
        """Expose only resolved values for one output."""
        if type(output) is not int or not 0 <= output < self.Y.shape[1]:
            raise ValueError("Invalid output index")
        rows = self.resolved(decision_time)[:, output]
        values = self.Y[rows, output : output + 1]
        if not len(values) or not torch.isfinite(values).all():
            raise ValueError("Expected nonempty finite resolved observations")
        return self.output_inputs(output, rows), values
