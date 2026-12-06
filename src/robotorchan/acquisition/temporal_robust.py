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

    def scenario_inputs(self, X: Tensor) -> tuple[Tensor, ...]:
        """Return full-input batches after each continuous perturbation."""
        if X.ndim < 2 or max(self.time_dim, *self.dimensions) >= X.shape[-1]:
            raise ValueError("Invalid full-input candidate shape")
        values = []
        for offset in self.offsets:
            scenario = X.clone()
            scenario[..., list(self.dimensions)] += offset.to(X)
            values.append(scenario)
        return tuple(values)

    def forward(self, X: Tensor) -> Tensor:
        utilities = torch.stack([self.acquisition(z) for z in self.scenario_inputs(X)], dim=-1)
        if self.log_worst_case:
            if torch.isnan(utilities).any() or torch.isposinf(utilities).any():
                raise ValueError("Expected log utilities without NaN or positive infinity")
        elif not torch.isfinite(utilities).all():
            raise ValueError("Expected finite scenario utilities")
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

    def scenario_inputs(self, X: Tensor) -> tuple[Tensor, ...]:
        """Return full-input batches after each binary flip scenario."""
        if X.ndim < 2 or max(self.time_dim, *self.dimensions) >= X.shape[-1]:
            raise ValueError("Invalid full-input candidate shape")
        bits = X[..., list(self.dimensions)]
        if not ((bits == 0) | (bits == 1)).all():
            raise ValueError("Expected binary decision coordinates")
        values = []
        for mask in self.flip_masks:
            scenario = X.clone()
            scenario[..., list(self.dimensions)] = torch.where(mask.to(X.device), 1 - bits, bits)
            values.append(scenario)
        return tuple(values)

    def forward(self, X: Tensor) -> Tensor:
        utilities = torch.stack([self.acquisition(z) for z in self.scenario_inputs(X)], dim=-1)
        if self.log_worst_case:
            if torch.isnan(utilities).any() or torch.isposinf(utilities).any():
                raise ValueError("Expected log utilities without NaN or positive infinity")
        elif not torch.isfinite(utilities).all():
            raise ValueError("Expected finite scenario utilities")
        return self.risk(utilities)


class TemporalCategoricalRobustAcquisition(AcquisitionFunction):
    """Evaluate shared categorical transition scenarios without numeric interpolation.

    For each selected dimension, levels is a vector of category codes and
    transitions is a matrix [num_scenarios, num_levels] of destination codes.
    The same scenario is applied to every row of a q-batch.
    """

    def __init__(
        self,
        acquisition: AcquisitionFunction,
        levels: dict[int, Tensor],
        transitions: dict[int, Tensor],
        *,
        time_dim: int = 0,
        risk: RiskMeasure | None = None,
        log_worst_case: bool = False,
    ) -> None:
        super().__init__(model=acquisition.model)
        if (
            not levels
            or levels.keys() != transitions.keys()
            or type(time_dim) is not int
            or time_dim < 0
            or time_dim in levels
            or any(type(dim) is not int or dim < 0 for dim in levels)
        ):
            raise ValueError("Expected aligned category transitions on non-time dimensions")
        self.dimensions = tuple(sorted(levels))
        self.time_dim = time_dim
        self.acquisition = acquisition
        if log_worst_case and risk is not None and not isinstance(risk, WorstCase):
            raise ValueError("Log worst-case aggregation requires WorstCase risk")
        self.risk = WorstCase() if risk is None else risk
        self.log_worst_case = log_worst_case
        count = None
        for dim in self.dimensions:
            codes, table = levels[dim], transitions[dim]
            if (
                codes.ndim != 1
                or not len(codes)
                or not codes.is_floating_point()
                or not torch.isfinite(codes).all()
                or len(torch.unique(codes)) != len(codes)
                or table.ndim != 2
                or table.shape[1] != len(codes)
                or not len(table)
                or table.dtype != codes.dtype
                or table.device != codes.device
                or not (table[..., None] == codes).any(-1).all()
                or (count is not None and len(table) != count)
            ):
                raise ValueError("Expected valid category codes and aligned transition tables")
            count = len(table)
            self.register_buffer(f"levels_{dim}", codes.detach().clone())
            self.register_buffer(f"transitions_{dim}", table.detach().clone())
        self.num_scenarios = count

    def scenario_inputs(self, X: Tensor) -> tuple[Tensor, ...]:
        """Return transformed full-input batches, preserving time and context."""
        if X.ndim < 2 or max(self.time_dim, *self.dimensions) >= X.shape[-1]:
            raise ValueError("Invalid full-input candidate shape")
        indices = {}
        for dim in self.dimensions:
            codes = getattr(self, f"levels_{dim}").to(X)
            matches = X[..., dim, None] == codes
            if not matches.any(-1).all():
                raise ValueError("Candidate contains an unknown category")
            indices[dim] = matches.long().argmax(-1)
        scenarios = []
        for i in range(self.num_scenarios):
            scenario = X.clone()
            for dim in self.dimensions:
                table = getattr(self, f"transitions_{dim}").to(X)
                scenario[..., dim] = table[i][indices[dim]]
            scenarios.append(scenario)
        return tuple(scenarios)

    def forward(self, X: Tensor) -> Tensor:
        utilities = torch.stack([self.acquisition(z) for z in self.scenario_inputs(X)], dim=-1)
        if self.log_worst_case:
            if torch.isnan(utilities).any() or torch.isposinf(utilities).any():
                raise ValueError("Expected log utilities without NaN or positive infinity")
        elif not torch.isfinite(utilities).all():
            raise ValueError("Expected finite scenario utilities")
        return self.risk(utilities)
