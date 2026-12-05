"""Scenario-weighted acquisition utility for exogenous future contexts."""

from collections.abc import Sequence

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models import ModelListGP
from botorch.models.model import Model
from botorch.sampling.normal import SobolQMCNormalSampler
from torch import Tensor, nn

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.temporal_multiobjective import make_temporal_logehvi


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
        scenario_acquisitions: Sequence[AcquisitionFunction] | None = None,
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
        if scenario_acquisitions is not None and (
            len(scenario_acquisitions) != len(scenarios)
            or any(acq.model is not acquisition.model for acq in scenario_acquisitions)
        ):
            raise ValueError("Scenario acquisitions must align and share the same model")
        self.acquisition = acquisition
        self.scenario_acquisitions = (
            None if scenario_acquisitions is None else nn.ModuleList(scenario_acquisitions)
        )
        self.context_indices = context_indices
        self.log_utility = log_utility
        self.register_buffer("scenarios", scenarios.detach().clone())
        normalized = weights / weights.max()
        self.register_buffer("weights", (normalized / normalized.sum()).detach().clone())

    def forward(self, X: Tensor) -> Tensor:
        if X.ndim < 2 or max(self.context_indices) >= X.shape[-1]:
            raise ValueError("Expected full-input candidates containing forecast coordinates")
        values, active_weights = [], []
        for i, scenario in enumerate(self.scenarios):
            if self.weights[i] == 0:
                continue
            candidate = X.clone()
            candidate[..., list(self.context_indices)] = scenario.to(X)
            acquisition = (
                self.acquisition
                if self.scenario_acquisitions is None
                else self.scenario_acquisitions[i]
            )
            values.append(acquisition(candidate))
            active_weights.append(self.weights[i])
        utilities = torch.stack(values, dim=-1)
        weights = torch.stack(active_weights).to(utilities)
        if self.log_utility:
            return torch.logsumexp(utilities + weights.log(), dim=-1)
        return (utilities * weights).sum(dim=-1)


def make_forecast_logei(
    model: Model,
    reference_X: Tensor,
    context_indices: tuple[int, ...],
    scenarios: Tensor,
    *,
    weights: Tensor | None = None,
    q: int = 1,
    maximize: bool = True,
    mc_samples: int = 32,
    seed: int = 0,
) -> ForecastAwareAcquisition:
    """Aggregate native LogEI with a plug-in reference for each forecast scenario.

    The reference design pool must be feasible for all forecast scenarios.
    Context columns are replaced, while time and decision coordinates are
    shared. Reference feasibility and target time are caller responsibilities.
    """
    if (
        reference_X.ndim != 2
        or not len(reference_X)
        or not reference_X.is_floating_point()
        or not torch.isfinite(reference_X).all()
        or not context_indices
        or len(set(context_indices)) != len(context_indices)
        or any(type(i) is not int or not 0 <= i < reference_X.shape[1] for i in context_indices)
        or scenarios.ndim != 2
        or scenarios.shape[1] != len(context_indices)
        or not len(scenarios)
        or scenarios.dtype != reference_X.dtype
        or scenarios.device != reference_X.device
        or not torch.isfinite(scenarios).all()
    ):
        raise ValueError("Expected aligned reference designs and forecast scenarios")
    if type(mc_samples) is not int or mc_samples < 1:
        raise ValueError("mc_samples must be a positive integer")
    acquisitions = []
    for scenario in scenarios:
        reference = reference_X.clone()
        reference[:, list(context_indices)] = scenario
        acquisitions.append(
            make_dynamic_acquisition(
                model,
                method="ei",
                q=q,
                reference_X=reference,
                maximize=maximize,
                sampler=SobolQMCNormalSampler(torch.Size([mc_samples]), seed=seed),
            )
        )
    return ForecastAwareAcquisition(
        acquisitions[0],
        context_indices,
        scenarios,
        weights=weights,
        log_utility=True,
        scenario_acquisitions=acquisitions,
    )


def make_forecast_logehvi(
    model: ModelListGP,
    reference_X: Tensor,
    ref_point: Tensor,
    context_indices: tuple[int, ...],
    scenarios: Tensor,
    *,
    target_time: float,
    time_dim: int = 0,
    objective_indices: Sequence[int],
    constraint_indices: Sequence[int] = (),
    weights: Tensor | None = None,
    mc_samples: int = 128,
    seed: int | None = None,
) -> ForecastAwareAcquisition:
    """Expected conditional hypervolume improvement over context scenarios.

    Each scenario has its own predicted Pareto partition; the reference point
    and nominal decisions are shared. The caller supplies a common feasible
    input reference pool at target_time. Output constraints use native qLogEHVI.
    """
    if (
        reference_X.ndim != 2
        or not len(reference_X)
        or not reference_X.is_floating_point()
        or not torch.isfinite(reference_X).all()
        or type(time_dim) is not int
        or not -reference_X.shape[1] <= time_dim < reference_X.shape[1]
        or not context_indices
        or len(set(context_indices)) != len(context_indices)
        or any(type(i) is not int or not 0 <= i < reference_X.shape[1] for i in context_indices)
        or time_dim % reference_X.shape[1] in context_indices
        or scenarios.ndim != 2
        or scenarios.shape[1] != len(context_indices)
        or not len(scenarios)
        or scenarios.dtype != reference_X.dtype
        or scenarios.device != reference_X.device
        or not torch.isfinite(scenarios).all()
    ):
        raise ValueError("Expected aligned reference designs and non-time forecast coordinates")
    acquisitions = []
    for scenario in scenarios:
        reference = reference_X.clone()
        reference[:, list(context_indices)] = scenario
        acquisitions.append(
            make_temporal_logehvi(
                model,
                reference,
                ref_point,
                target_time=target_time,
                time_dim=time_dim,
                objective_indices=objective_indices,
                constraint_indices=constraint_indices,
                mc_samples=mc_samples,
                seed=seed,
            )
        )
    return ForecastAwareAcquisition(
        acquisitions[0],
        context_indices,
        scenarios,
        weights=weights,
        log_utility=True,
        scenario_acquisitions=acquisitions,
    )
