"""Alternating mixed decision search at a fixed evaluation time."""

import math

import torch
from botorch.acquisition.acquisition import AcquisitionFunction, OneShotAcquisitionFunction
from torch import Tensor

from robotorchan.optim.base import SearchResult
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.constraints.evaluation import candidate_is_feasible
from robotorchan.optim.constraints.validation import validate_candidate_constraints
from robotorchan.optim.contextual import ContextualOptimizer
from robotorchan.optim.domains.variable_space import MixedVariableSpace


def optimize_temporal_alternating(
    acquisition: AcquisitionFunction,
    initial_points: Tensor,
    space: MixedVariableSpace,
    *,
    decision_time: float,
    target_time: float,
    time_dim: int = 0,
    context_indices: tuple[int, ...] = (),
    context: Tensor | None = None,
    constraints: CandidateConstraints | None = None,
    max_steps: int = 10,
    num_samples: int = 64,
    seed: int = 0,
) -> SearchResult:
    """Alternate sampled continuous updates and discrete coordinate neighbors.

    Initial points are full-input feasible q=1 restarts, including fixed time
    and context. Integer neighbors differ by one; category neighbors use all
    other legal codes. Continuous updates use the existing Sobol optimizer
    with all discrete coordinates fixed. Strict improvement is required.
    This is a local, derivative-free heuristic, not joint q-batch search.
    """
    if isinstance(acquisition, OneShotAcquisitionFunction):
        raise NotImplementedError("Alternating search does not support one-shot acquisitions")
    bounds = space.bounds
    fixed_dims = (time_dim, *context_indices)
    if (
        any(type(i) is not int or not 0 <= i < space.input_dim for i in fixed_dims)
        or len(set(fixed_dims)) != len(fixed_dims)
        or time_dim not in space.continuous_dims
        or not math.isfinite(decision_time)
        or not math.isfinite(target_time)
        or target_time < decision_time
    ):
        raise ValueError("Invalid fixed coordinates or temporal clocks")
    if (
        type(max_steps) is not int
        or max_steps < 1
        or type(num_samples) is not int
        or num_samples < 1
    ):
        raise ValueError("Expected positive search budgets")
    if context is None:
        context = bounds.new_empty(0)
    if (
        context.shape != (len(context_indices),)
        or context.dtype != bounds.dtype
        or context.device != bounds.device
        or not torch.isfinite(context).all()
    ):
        raise ValueError("Expected aligned fixed context")
    fixed = dict(zip(fixed_dims, [target_time, *context.tolist()], strict=True))
    space.validate_fixed_features(fixed)
    continuous = tuple(i for i in space.continuous_dims if i not in fixed_dims)
    discrete = tuple(
        i for i in (*space.integer_dims, *space.categorical_dims) if i not in fixed_dims
    )
    if not continuous or not discrete:
        raise ValueError("Alternating search requires continuous and discrete decisions")
    if (
        initial_points.ndim != 2
        or initial_points.shape[1] != space.input_dim
        or not len(initial_points)
        or initial_points.dtype != bounds.dtype
        or initial_points.device != bounds.device
        or not torch.isfinite(initial_points).all()
    ):
        raise ValueError("Expected aligned full-input restart points")
    validate_candidate_constraints(constraints, bounds=bounds, q=1)

    def score(point: Tensor) -> Tensor:
        with torch.no_grad():
            value = acquisition(point.reshape(1, 1, -1))
        if value.numel() != 1 or not torch.isfinite(value).all():
            raise ValueError("Expected one finite acquisition value")
        return value.detach().reshape(())

    best, best_value = None, None
    history = []
    for restart, initial in enumerate(initial_points):
        space.validate_fixed_features(dict(enumerate(initial.tolist())))
        if any(initial[i] != bounds.new_tensor(v) for i, v in fixed.items()):
            raise ValueError("Restart does not preserve fixed coordinates")
        current = initial.detach().clone()
        if not candidate_is_feasible(current.unsqueeze(0), constraints):
            continue
        value = score(current)
        trace = [float(value)]
        for step in range(max_steps):
            previous = value
            # Include the current point as a feasible fallback; Sobol may
            # not sample a feasible point in a narrow conditional region.
            held = tuple(i for i in range(space.input_dim) if i not in continuous)
            search = ContextualOptimizer(
                decision_indices=continuous,
                context_indices=held,
                bounds=bounds,
                optimizer="sobol",
                variable_space=space,
                constraints=constraints,
            )
            try:
                proposal, _ = search.optimize(
                    acq_function=acquisition,
                    context=current[list(held)],
                    q=1,
                    raw_samples=num_samples,
                    seed=seed + restart * max_steps + step,
                )
            except ValueError as error:
                if "feasible" not in str(error).lower():
                    raise
            else:
                if candidate_is_feasible(proposal, constraints):
                    proposed_value = score(proposal[0])
                    if proposed_value > value:
                        current, value = proposal[0].detach().clone(), proposed_value
            # Best improving single-coordinate discrete move.
            neighbor, neighbor_value = current, value
            for dim in discrete:
                if dim in space.integer_dims:
                    choices = (float(current[dim]) - 1, float(current[dim]) + 1)
                else:
                    choices = space.categorical_values[dim]
                for choice in choices:
                    if choice == current[dim] or not bounds[0, dim] <= choice <= bounds[1, dim]:
                        continue
                    trial = current.clone()
                    trial[dim] = choice
                    if not candidate_is_feasible(trial.unsqueeze(0), constraints):
                        continue
                    trial_value = score(trial)
                    if trial_value > neighbor_value:
                        neighbor, neighbor_value = trial, trial_value
            current, value = neighbor, neighbor_value
            trace.append(float(value))
            if value <= previous:
                break
        history.append(tuple(trace))
        if best_value is None or value > best_value:
            best, best_value = current, value
    if best is None or best_value is None:
        raise ValueError("No feasible alternating restart")
    return SearchResult(
        candidates=best.unsqueeze(0),
        acquisition_value=best_value,
        metadata={"utility_history": tuple(history)},
    )
