"""Curve improvement and joint acquisition search over profile coefficients."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from botorch.acquisition.acquisition import AcquisitionFunction, OneShotAcquisitionFunction
from botorch.acquisition.logei import qLogExpectedImprovement, qLogNoisyExpectedImprovement
from botorch.models.model import Model
from botorch.sampling.base import MCSampler
from torch import Tensor

from robotorchan.functional.basis import FunctionalBasis
from robotorchan.objectives.functional import CurveObjective
from robotorchan.optim.backend_support.runtime import validate_bounds
from robotorchan.optim.base import SearchResult
from robotorchan.optim.constraints.contracts import LinearConstraint
from robotorchan.optim.dispatch import optimize_acqf


def make_curve_improvement(
    model: Model,
    objective: CurveObjective,
    *,
    noisy: bool = False,
    sampler: MCSampler | None = None,
    X_pending: Tensor | None = None,
) -> qLogExpectedImprovement | qLogNoisyExpectedImprovement:
    """Build native log improvement for a model returning complete curve draws.

    Use the original observed scores for noiseless improvement. For noisy
    improvement jointly resample all training designs and candidates.
    """
    x = getattr(model, "raw_train_X", None)
    y = getattr(model, "raw_train_Y", None)
    if x is None or y is None or x.ndim != 2 or y.ndim != 2 or x.size(0) != y.size(0):
        raise ValueError("Expected a model with original training designs and complete curve rows.")
    if y.dtype != objective.grid.dtype or y.device != objective.grid.device:
        raise ValueError("Objective must match training curve dtype and device.")
    grid = getattr(getattr(model, "output_reducer", None), "grid", None)
    if grid is not None and not torch.equal(grid, objective.grid):
        raise ValueError("Objective grid must match the model output grid.")
    if objective.metric == "peak_position" and objective.temperature is None:
        raise ValueError("Use positive temperature for differentiable peak location.")
    if (
        not torch.isfinite(y).all()
        or y.size(-1) != objective.grid.numel() * objective.channel_weights.numel()
    ):
        raise ValueError("Expected complete observations matching the curve objective.")
    if noisy:
        # A decoded low-rank posterior need not have a nonsingular output root.
        return qLogNoisyExpectedImprovement(
            model=model,
            X_baseline=x,
            objective=objective,
            sampler=sampler,
            X_pending=X_pending,
            cache_root=False,
            prune_baseline=False,
        )
    return qLogExpectedImprovement(
        model=model,
        best_f=objective(y).max().detach(),
        objective=objective,
        sampler=sampler,
        X_pending=X_pending,
    )


class _ProfileAcquisition(AcquisitionFunction):
    def __init__(self, acquisition: AcquisitionFunction, basis: FunctionalBasis) -> None:
        super().__init__(model=acquisition.model)
        self.acquisition = acquisition
        self.basis = basis

    def decode(self, X: Tensor) -> Tensor:
        rank = self.basis.output_dim
        values = self.basis.inverse_transform(X[..., -rank:])
        return torch.cat((X[..., :-rank], values), -1)

    def forward(self, X: Tensor) -> Tensor:
        return self.acquisition(self.decode(X))


def _profile_limits(
    basis: FunctionalBasis, bounds: Tensor, limits: Tensor
) -> tuple[LinearConstraint, ...]:
    """Translate the two sides of lower <= mean + B a <= upper."""
    if (
        limits.device != bounds.device
        or limits.dtype != bounds.dtype
        or not torch.isfinite(limits).all()
    ):
        raise ValueError("Profile limits must be finite and match bounds dtype and device.")
    if limits.shape != (2, basis.input_dim) or (limits[0] >= limits[1]).any():
        raise ValueError("Expected ordered profile_bounds [2,m].")
    idx = torch.arange(bounds.size(1) - basis.output_dim, bounds.size(1), device=bounds.device)
    constraints = []
    for row, offset, lo, hi in zip(basis.matrix, basis.mean, limits[0], limits[1], strict=True):
        if not row.any():
            if not lo <= offset <= hi:
                raise ValueError("Infeasible fixed profile value.")
            continue
        constraints.extend([(idx, row, float(lo - offset)), (idx, -row, float(offset - hi))])
    return tuple(constraints)


def optimize_profile_acqf(
    acq_function: AcquisitionFunction,
    bounds: Tensor,
    basis: FunctionalBasis,
    *,
    q: int = 1,
    num_restarts: int = 10,
    raw_samples: int = 512,
    profile_bounds: Tensor | None = None,
    fixed_features: dict[int, float] | None = None,
    integer_dims: Sequence[int] | None = None,
    categorical_values: Mapping[int, Sequence[float]] | None = None,
    options: dict[str, Any] | None = None,
) -> SearchResult:
    """Optimize one input profile per design, optionally with scalar settings.

    bounds columns are [settings, coefficients]. The GP receives [settings,
    decoded nodes]. Optional profile_bounds [2] or [2,m] apply at grid nodes.
    Return packed GP candidates with controls and profiles in metadata.
    """
    validate_bounds(bounds)
    if isinstance(acq_function, OneShotAcquisitionFunction):
        raise NotImplementedError("One-shot auxiliary variables cannot be decoded as profiles.")
    if bounds.dtype != basis.grid.dtype or bounds.device != basis.grid.device:
        raise ValueError("Basis and bounds must share dtype and device.")
    d = bounds.size(1) - basis.output_dim
    if d < 0 or type(q) is not int or q < 1:
        raise ValueError("Provide all coefficient bounds and a positive integer q.")
    discrete = (*tuple(integer_dims or ()), *tuple(categorical_values or {}))
    if any(not 0 <= i < d for i in discrete):
        raise ValueError("Discrete indices must refer to leading settings.")
    if discrete and q > 1:
        raise NotImplementedError(
            "Discrete settings require q=1. Continuous batches use joint search."
        )
    frozen = FunctionalBasis.from_state_dict(basis.state_dict())
    wrapped = _ProfileAcquisition(acq_function, frozen)
    constraints = None
    if profile_bounds is not None:
        if profile_bounds.shape == (2,):
            profile_bounds = profile_bounds[:, None].expand(2, frozen.input_dim)
        constraints = _profile_limits(frozen, bounds, profile_bounds) or None
    controls, _ = optimize_acqf(
        wrapped,
        bounds,
        q,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        options=options,
        fixed_features=fixed_features,
        inequality_constraints=constraints,
        integer_dims=integer_dims,
        categorical_values=categorical_values,
    )
    with torch.no_grad():
        candidates = wrapped.decode(controls)
        profiles = candidates[..., d:]
        if not torch.isfinite(candidates).all():
            raise RuntimeError("Nonfinite decoded candidate.")
        for values, limits in ((controls, bounds), (profiles, profile_bounds)):
            if (
                limits is not None
                and ((values < limits[0] - 1e-6) | (values > limits[1] + 1e-6)).any()
            ):
                raise RuntimeError("Candidate violates bounds after reconstruction.")
        if q > 1 and (torch.pdist(candidates, p=float("inf")) <= 1e-7).any():
            raise RuntimeError("Duplicate decoded candidates within batch.")
        value = acq_function(candidates).reshape(())
        if not torch.isfinite(value):
            raise RuntimeError("Nonfinite acquisition at decoded candidates.")
    return SearchResult(
        candidates,
        value,
        metadata={
            "settings": controls[..., :d],
            "coefficients": controls[..., d:],
            "profiles": profiles,
            "grid": frozen.grid,
        },
    )
