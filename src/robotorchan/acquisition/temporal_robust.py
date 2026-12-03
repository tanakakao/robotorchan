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
    feasibility in every scenario.
    """

    def __init__(
        self,
        acquisition: AcquisitionFunction,
        offsets: Tensor,
        *,
        dimensions: tuple[int, ...],
        time_dim: int = 0,
        risk: RiskMeasure | None = None,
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
        self.risk = WorstCase() if risk is None else risk
        self.register_buffer("offsets", offsets.detach().clone())

    def forward(self, X: Tensor) -> Tensor:
        if X.ndim < 2 or max(self.time_dim, *self.dimensions) >= X.shape[-1]:
            raise ValueError("Invalid full-input candidate shape")
        values = []
        for offset in self.offsets:
            scenario = X.clone()
            scenario[..., list(self.dimensions)] += offset.to(X)
            values.append(self.acquisition(scenario))
        return self.risk(torch.stack(values, dim=-1))
