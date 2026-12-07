"""Finite-design optimization at an exogenous evaluation time."""

import math
from collections.abc import Callable
from itertools import islice, permutations

import torch
from botorch.acquisition.acquisition import AcquisitionFunction, OneShotAcquisitionFunction
from torch import Tensor

from robotorchan.optim.base import SearchResult
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.constraints.evaluation import candidate_is_feasible
from robotorchan.optim.constraints.validation import validate_candidate_constraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.strategies.combinatorial import HammingLocalSearchStrategy


def optimize_temporal_discrete(
    acquisition: AcquisitionFunction,
    designs: Tensor,
    bounds: Tensor,
    *,
    decision_time: float,
    target_time: float,
    time_dim: int = 0,
    context_indices: tuple[int, ...] = (),
    context: Tensor | None = None,
    variable_space: MixedVariableSpace | None = None,
    evaluated_X: Tensor | None = None,
    pending_X: Tensor | None = None,
    exclude_previous_times: bool = False,
    constraints: CandidateConstraints | None = None,
    q: int = 1,
    max_batches: int = 100_000,
    chunk_size: int = 256,
) -> tuple[Tensor, Tensor]:
    """Enumerate ordered distinct batches from an explicit decision-only pool.

    Insert fixed time/context columns without relaxing discrete decisions.
    Evaluated and pending full-input rows exclude matching decisions at the
    target time, irrespective of context. Historical repeats at other times
    are allowed unless exclude_previous_times is set. History and pending
    rows must be known at decision_time; this function does not fit a model.

    Ordered batches support asymmetric inter-point constraints. Enumeration
    is exact for deterministic acquisition values, subject to the explicit
    permutation budget. No large-space search or asynchronous scheduling
    is implied.
    """
    if isinstance(acquisition, OneShotAcquisitionFunction):
        raise NotImplementedError("Temporal one-shot acquisitions require dedicated optimization")
    if (
        bounds.ndim != 2
        or bounds.shape[0] != 2
        or not bounds.is_floating_point()
        or not torch.isfinite(bounds).all()
        or (bounds[0] > bounds[1]).any()
    ):
        raise ValueError("Expected finite aligned bounds")
    d = bounds.shape[-1]
    fixed_dims = (time_dim, *context_indices)
    if (
        any(type(i) is not int or not 0 <= i < d for i in fixed_dims)
        or len(set(fixed_dims)) != len(fixed_dims)
        or len(fixed_dims) >= d
    ):
        raise ValueError("Expected distinct fixed coordinates and at least one decision")
    decisions = tuple(i for i in range(d) if i not in fixed_dims)
    if (
        designs.ndim != 2
        or designs.shape[1] != len(decisions)
        or not len(designs)
        or designs.dtype != bounds.dtype
        or designs.device != bounds.device
        or not torch.isfinite(designs).all()
    ):
        raise ValueError("Expected finite decision-only designs matching bounds")
    if (
        not math.isfinite(decision_time)
        or not math.isfinite(target_time)
        or target_time < decision_time
        or type(q) is not int
        or q < 1
        or type(max_batches) is not int
        or max_batches < 1
        or type(chunk_size) is not int
        or chunk_size < 1
    ):
        raise ValueError("Invalid clocks, q or enumeration budget")
    if context is None:
        context = bounds.new_empty(0)
    if (
        context.shape != (len(context_indices),)
        or context.dtype != bounds.dtype
        or context.device != bounds.device
        or not torch.isfinite(context).all()
    ):
        raise ValueError("Expected aligned fixed context")
    choices = bounds.new_empty((len(designs), d))
    choices[:, list(decisions)] = designs
    choices[:, time_dim] = target_time
    choices[:, list(context_indices)] = context
    if ((choices < bounds[0]) | (choices > bounds[1])).any():
        raise ValueError("Candidate outside bounds")
    if variable_space is not None:
        if not torch.equal(variable_space.bounds, bounds):
            raise ValueError("Variable space bounds must match")
        if time_dim not in variable_space.continuous_dims:
            raise ValueError("Time must be continuous")
        for row in choices:
            variable_space.validate_fixed_features(dict(enumerate(row.tolist())))
    choices = torch.unique(choices, dim=0)
    for archive in (evaluated_X, pending_X):
        if archive is None:
            continue
        if (
            archive.ndim != 2
            or archive.shape[1] != d
            or archive.dtype != bounds.dtype
            or archive.device != bounds.device
            or not torch.isfinite(archive).all()
        ):
            raise ValueError("Expected finite aligned exclusion archive")
        if not exclude_previous_times:
            archive = archive[archive[:, time_dim] == choices.new_tensor(target_time)]
        if len(archive):
            matches = (choices[:, None, list(decisions)] == archive[None, :, list(decisions)]).all(
                dim=-1
            )
            choices = choices[~matches.any(dim=-1)]
    if len(choices) < q:
        raise ValueError("Not enough distinct available designs")
    validate_candidate_constraints(constraints, bounds=bounds, q=q)
    if math.perm(len(choices), q) > max_batches:
        raise ValueError("Finite batch enumeration exceeds max_batches")
    iterator = permutations(range(len(choices)), q)
    best, best_value = None, None
    while indices := list(islice(iterator, chunk_size)):
        batches = choices[torch.tensor(indices, device=choices.device)]
        if constraints is not None:
            batches = batches[candidate_is_feasible(batches, constraints)]
        if not len(batches):
            continue
        with torch.no_grad():
            values = acquisition(batches)
        if values.numel() != len(batches):
            raise ValueError("Expected one acquisition value per batch")
        values = values.reshape(-1)
        valid = torch.isfinite(values)
        if not valid.any():
            continue
        batches, values = batches[valid], values[valid]
        index = values.argmax()
        if best_value is None or values[index] > best_value:
            best, best_value = batches[index], values[index]
    if best is None or best_value is None:
        raise ValueError("No feasible batch with finite acquisition value")
    return best.detach(), best_value.detach()


def optimize_temporal_hamming(
    acquisition: AcquisitionFunction,
    initial_points: Tensor,
    space: MixedVariableSpace,
    *,
    decision_time: float,
    target_time: float,
    time_dim: int = 0,
    context_indices: tuple[int, ...] = (),
    context: Tensor | None = None,
    evaluated_X: Tensor | None = None,
    pending_X: Tensor | None = None,
    exclude_previous_times: bool = False,
    constraints: CandidateConstraints | None = None,
    max_steps: int = 100,
    trust_region_center: Tensor | None = None,
    trust_region_radius: int | None = None,
) -> SearchResult:
    """Search discrete decision coordinates while keeping time and context fixed.

    Restarts and the optional Hamming center are in decision-only coordinates.
    Archives and constraints use full model coordinates. The existing Hamming
    strategy performs q=1 local search; joint batch search is not implied.
    """
    if isinstance(acquisition, OneShotAcquisitionFunction):
        raise NotImplementedError("Temporal one-shot acquisitions require dedicated optimization")
    bounds = space.bounds
    fixed_dims = (time_dim, *context_indices)
    if (
        any(type(i) is not int or not 0 <= i < space.input_dim for i in fixed_dims)
        or len(set(fixed_dims)) != len(fixed_dims)
        or time_dim not in space.continuous_dims
        or len(fixed_dims) >= space.input_dim
    ):
        raise ValueError("Expected distinct fixed coordinates and continuous time")
    if (
        not math.isfinite(decision_time)
        or not math.isfinite(target_time)
        or target_time < decision_time
    ):
        raise ValueError("Invalid decision or target time")
    decisions = tuple(i for i in range(space.input_dim) if i not in fixed_dims)
    if any(i in space.continuous_dims for i in decisions):
        raise ValueError("Hamming search requires discrete decision coordinates")
    if context is None:
        context = bounds.new_empty(0)
    if (
        context.shape != (len(context_indices),)
        or context.dtype != bounds.dtype
        or context.device != bounds.device
        or not torch.isfinite(context).all()
    ):
        raise ValueError("Expected aligned fixed context")
    fixed = {time_dim: target_time, **dict(zip(context_indices, context.tolist(), strict=True))}
    space.validate_fixed_features(fixed)
    reduced = MixedVariableSpace(
        bounds[:, list(decisions)],
        integer_dims=tuple(j for j, i in enumerate(decisions) if i in space.integer_dims),
        categorical_values={
            j: space.categorical_values[i]
            for j, i in enumerate(decisions)
            if i in space.categorical_dims
        },
    )

    def expand(X: Tensor) -> Tensor:
        full = X.new_empty((*X.shape[:-1], space.input_dim))
        full[..., list(decisions)] = X
        for dim, value in fixed.items():
            full[..., dim] = value
        return full

    class FixedAcquisition(AcquisitionFunction):
        def forward(self, X):
            values = acquisition(expand(X))
            if not torch.isfinite(values).all():
                raise ValueError("Hamming search requires finite acquisition values")
            return values

    excluded = set()
    for archive in (evaluated_X, pending_X):
        if archive is None:
            continue
        if (
            archive.ndim != 2
            or archive.shape[1] != space.input_dim
            or archive.dtype != bounds.dtype
            or archive.device != bounds.device
            or not torch.isfinite(archive).all()
        ):
            raise ValueError("Expected finite aligned exclusion archive")
        if not exclude_previous_times:
            archive = archive[archive[:, time_dim] == bounds.new_tensor(target_time)]
        excluded.update(tuple(row) for row in archive[:, list(decisions)].tolist())

    reduced_constraints = None
    if constraints is not None and constraints.has_constraints:
        validate_candidate_constraints(constraints, bounds=bounds, q=1)

        def feasibility(X: Tensor) -> Tensor:
            feasible = candidate_is_feasible(expand(X).unsqueeze(0), constraints)
            return feasible.to(X).reshape(()) - 1

        reduced_constraints = CandidateConstraints(
            nonlinear_inequality_constraints=((feasibility, False),)
        )
    search = HammingLocalSearchStrategy(
        reduced,
        initial_points,
        constraints=reduced_constraints,
        excluded=excluded,
        max_steps=max_steps,
        trust_region_center=trust_region_center,
        trust_region_radius=trust_region_radius,
    )
    result = search.optimize(FixedAcquisition(acquisition.model))
    return SearchResult(
        candidates=expand(result.candidates),
        acquisition_value=result.acquisition_value,
        metadata=result.metadata,
    )


def discrete_scenario_constraints(
    scenario_inputs: Callable[[Tensor], tuple[Tensor, ...]],
    bounds: Tensor,
    *,
    q: int,
    constraints: CandidateConstraints | None = None,
    variable_space: MixedVariableSpace | None = None,
) -> CandidateConstraints:
    """Require nominal and every perturbed batch to satisfy input constraints.

    Intended for derivative-free discrete search. The transform must return
    full-input batches and preserve shape, dtype and device. Invalid scenario
    inputs are rejected before evaluating the acquisition.
    """
    validate_candidate_constraints(constraints, bounds=bounds, q=q)
    if variable_space is not None and not torch.equal(variable_space.bounds, bounds):
        raise ValueError("Variable space bounds must match")

    def feasible(X: Tensor) -> Tensor:
        if X.shape != (q, bounds.shape[-1]):
            raise ValueError("Expected full-input q-batch")
        scenarios = scenario_inputs(X)
        if not scenarios:
            raise ValueError("Expected at least one perturbation scenario")
        for z in (X, *scenarios):
            if X.shape != z.shape or X.dtype != z.dtype or X.device != z.device:
                raise ValueError("Scenario batches must preserve input contract")
            if (
                not torch.isfinite(z).all()
                or ((z < bounds[0]) | (z > bounds[1])).any()
                or not candidate_is_feasible(z, constraints)
            ):
                return X.new_tensor(-1.0)
            if variable_space is not None:
                for row in z:
                    try:
                        variable_space.validate_fixed_features(dict(enumerate(row.tolist())))
                    except ValueError:
                        return X.new_tensor(-1.0)
        return X.new_tensor(0.0)

    return CandidateConstraints(nonlinear_inequality_constraints=((feasible, False),))
