"""Scenario-weighted acquisition utility for exogenous future contexts."""

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor


class ForecastAwareAcquisition(AcquisitionFunction):
    """Average acquisition utility over a finite joint context forecast.

    Each scenario replaces the same exogenous coordinates across the q batch.
    The remaining coordinates represent a shared, nonanticipative decision.
    Weights are scenario probabilities, not posterior observation weights.
    For log-EI, set log_utility=True to aggregate in linear utility space.
    """

    def __init__(
        self,
        acquisition: AcquisitionFunction,
        context_indices: tuple[int, ...],
        scenarios: Tensor,
        *,
        weights: Tensor | None = None,
        log_utility: bool = False,
    ) -> None:
        super().__init__(model=acquisition.model)
        if (
            not context_indices
            or len(set(context_indices)) != len(context_indices)
            or any(type(i) is not int or i < 0 for i in context_indices)
            or scenarios.ndim != 2
            or scenarios.shape[1] != len(context_indices)
            or not len(scenarios)
            or not scenarios.is_floating_point()
            or not torch.isfinite(scenarios).all()
        ):
            raise ValueError("Expected finite scenarios and unique context coordinates")
        if weights is None:
            weights = scenarios.new_ones(len(scenarios))
        if (
            weights.shape != (len(scenarios),)
            or weights.dtype != scenarios.dtype
            or weights.device != scenarios.device
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("Expected finite nonnegative scenario weights with positive mass")
        self.acquisition = acquisition
        self.context_indices = context_indices
        self.log_utility = log_utility
        self.register_buffer("scenarios", scenarios.detach().clone())
        normalized = weights / weights.max()
        self.register_buffer("weights", (normalized / normalized.sum()).detach().clone())

    def forward(self, X: Tensor) -> Tensor:
        if X.ndim < 2 or max(self.context_indices) >= X.shape[-1]:
            raise ValueError("Expected full-input candidates containing forecast coordinates")
        values = []
        for scenario in self.scenarios:
            candidate = X.clone()
            candidate[..., list(self.context_indices)] = scenario.to(X)
            values.append(self.acquisition(candidate))
        utilities = torch.stack(values, dim=-1)
        weights = self.weights.to(utilities)
        if self.log_utility:
            return torch.logsumexp(utilities + weights.log(), dim=-1)
        return (utilities * weights).sum(dim=-1)
