"""Robust acquisition utilities over future environment and input perturbations."""

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.objectives.risk import RiskMeasure, WorstCase


class TemporalRobustAcquisition(AcquisitionFunction):
    """Aggregate scenario utilities of a shared nominal decision.

    Offsets act only on explicitly selected non-time coordinates, equally
    across the q batch. Environmental scenarios may be encoded as offsets
    from a fixed nominal context. Risk acts on acquisition utility, not on
    posterior outcome samples. The caller must enforce physical input
    feasibility in every scenario. For log utility, log_worst_case=True
    explicitly uses the monotonicity of log to preserve worst-case semantics.
    Other risk measures must not be applied to log utility as if it were linear.
    """

    def __init__(
        self,
        acquisition: AcquisitionFunction,
        offsets: Tensor,
        *,
        dimensions: tuple[int, ...],
        time_dim: int = 0,
        risk: RiskMeasure | None = None,
        log_worst_case: bool = False,
    ) -> None:
        super().__init__(model=acquisition.model)
        if (
            not dimensions
            or len(set(dimensions)) != len(dimensions)
            or any(type(i) is not int or i < 0 for i in dimensions)
            or type(time_dim) is not int
            or time_dim < 0
            or time_dim in dimensions
            or offsets.ndim != 2
            or offsets.shape != (len(offsets), len(dimensions))
            or not len(offsets)
            or not offsets.is_floating_point()
            or not torch.isfinite(offsets).all()
        ):
            raise ValueError("Expected finite offsets on non-time dimensions")
        self.acquisition = acquisition
        self.dimensions = dimensions
        self.time_dim = time_dim
        if log_worst_case and risk is not None and not isinstance(risk, WorstCase):
            raise ValueError("Log worst-case aggregation requires WorstCase risk")
        self.risk = WorstCase() if risk is None else risk
        self.log_worst_case = log_worst_case
        self.register_buffer("offsets", offsets.detach().clone())

    def forward(self, X: Tensor) -> Tensor:
        if X.ndim < 2 or max(self.time_dim, *self.dimensions) >= X.shape[-1]:
            raise ValueError("Invalid full-input candidate shape")
        values = []
        for offset in self.offsets:
            scenario = X.clone()
            scenario[..., list(self.dimensions)] += offset.to(X)
            values.append(self.acquisition(scenario))
        utilities = torch.stack(values, dim=-1)
        if self.log_worst_case and (
            torch.isnan(utilities).any() or torch.isposinf(utilities).any()
        ):
            raise ValueError("Expected log utilities without NaN or positive infinity")
        return self.risk(utilities)


class TemporalBinaryRobustAcquisition(AcquisitionFunction):
    """Aggregate acquisition utilities over shared binary flip scenarios.

    Each boolean mask specifies which decision bits flip in every batch row.
    Time and unselected coordinates remain unchanged. Scenario risk is applied
    to acquisition utility, not posterior outcomes. Callers must ensure that
    perturbed designs satisfy physical constraints. Log utilities support only
    worst-case aggregation.
    """

    def __init__(
        self,
        acquisition: AcquisitionFunction,
        flip_masks: Tensor,
        *,
        dimensions: tuple[int, ...],
        time_dim: int = 0,
        risk: RiskMeasure | None = None,
        log_worst_case: bool = False,
    ) -> None:
        super().__init__(model=acquisition.model)
        if (
            not dimensions
            or len(set(dimensions)) != len(dimensions)
            or any(type(i) is not int or i < 0 for i in dimensions)
            or type(time_dim) is not int
            or time_dim < 0
            or time_dim in dimensions
            or flip_masks.ndim != 2
            or flip_masks.shape[1] != len(dimensions)
            or not len(flip_masks)
            or flip_masks.dtype != torch.bool
        ):
            raise ValueError("Expected boolean flip masks on non-time dimensions")
        if log_worst_case and risk is not None and not isinstance(risk, WorstCase):
            raise ValueError("Log worst-case aggregation requires WorstCase risk")
        self.acquisition = acquisition
        self.dimensions = dimensions
        self.time_dim = time_dim
        self.risk = WorstCase() if risk is None else risk
        self.log_worst_case = log_worst_case
        self.register_buffer("flip_masks", flip_masks.detach().clone())

    def forward(self, X: Tensor) -> Tensor:
        if X.ndim < 2 or max(self.time_dim, *self.dimensions) >= X.shape[-1]:
            raise ValueError("Invalid full-input candidate shape")
        bits = X[..., list(self.dimensions)]
        if not ((bits == 0) | (bits == 1)).all():
            raise ValueError("Expected binary decision coordinates")
        values = []
        for mask in self.flip_masks:
            scenario = X.clone()
            scenario[..., list(self.dimensions)] = torch.where(mask.to(X.device), 1 - bits, bits)
            values.append(self.acquisition(scenario))
        utilities = torch.stack(values, dim=-1)
        if self.log_worst_case:
            if torch.isnan(utilities).any() or torch.isposinf(utilities).any():
                raise ValueError("Expected log utilities without NaN or positive infinity")
        elif not torch.isfinite(utilities).all():
            raise ValueError("Expected finite scenario utilities")
        return self.risk(utilities)
