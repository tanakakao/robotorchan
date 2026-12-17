"""Joint finite fidelity and evaluation-mask search at a fixed time."""

import math
from itertools import product

import torch
from botorch.acquisition.acquisition import AcquisitionFunction, OneShotAcquisitionFunction
from torch import Tensor

from robotorchan.optim.backends.sampling import (
    sample_candidate_batches,
    sample_mixed_candidate_batches,
)
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.constraints.evaluation import candidate_is_feasible
from robotorchan.optim.constraints.validation import validate_candidate_constraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.temporal.cost import TemporalScenarioCost
from robotorchan.workflow.cost_budget import CostBudget


def _sample_fidelity_pool(
    bounds: Tensor,
    *,
    variable_space: MixedVariableSpace | None,
    time_dim: int,
    evaluation_time: float,
    fidelity_dim: int,
    fidelity_levels: Tensor,
    context_indices: tuple[int, ...],
    context: Tensor,
    num_samples: int,
    q: int,
    seed: int | None,
) -> Tensor:
    """Draw a shared legal design pool before assigning row/output fidelities."""
    if variable_space is None:
        pool = sample_candidate_batches(bounds, num_samples, q, seed=seed)
    else:
        if not variable_space.matches_bounds(bounds):
            raise ValueError("Variable space must match bounds")
        if time_dim not in variable_space.continuous_dims:
            raise ValueError("Time must be continuous")
        fixed = dict(zip(context_indices, context.tolist(), strict=True))
        for level in fidelity_levels.tolist():
            variable_space.validate_fixed_features(
                {**fixed, time_dim: evaluation_time, fidelity_dim: level}
            )
        pool = sample_mixed_candidate_batches(variable_space, num_samples, q=q, seed=seed)
    pool[..., time_dim] = evaluation_time
    pool[..., list(context_indices)] = context
    return pool


def _best_affordable_batch(
    acquisition: AcquisitionFunction,
    candidates: Tensor,
    mask: Tensor,
    cost: Tensor,
    scenario_cost: TemporalScenarioCost | None,
    budget: CostBudget,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Return the original pool index, signed cost-adjusted score and reservation."""
    expected = reservation = cost.expand(len(candidates))
    if scenario_cost is not None:
        estimate = scenario_cost(candidates, mask)
        expected, reservation = estimate.expected, estimate.reservation
    affordable = reservation <= budget.remaining
    if not affordable.any():
        return None
    acquisition.X_evaluation_mask = mask
    affordable_candidates = candidates[affordable]
    utility = acquisition(affordable_candidates)
    if utility.shape != (len(affordable_candidates),) or not torch.isfinite(utility).all():
        raise ValueError("Expected finite scalar utility per candidate batch")
    expected = expected[affordable]
    scores = torch.where(utility >= 0, utility / expected, utility * expected)
    local_index = scores.argmax()
    index = torch.where(affordable)[0][local_index]
    return index, scores[local_index], reservation[index]


def optimize_temporal_mixed_fidelity(
    acquisition: AcquisitionFunction,
    bounds: Tensor,
    masks: Tensor,
    *,
    decision_time: float,
    evaluation_time: float,
    fidelity_dim: int,
    fidelity_levels: Tensor,
    output_costs: Tensor | None = None,
    scenario_cost: TemporalScenarioCost | None = None,
    budget: CostBudget,
    time_dim: int = 0,
    context_indices: tuple[int, ...] = (),
    context: Tensor | None = None,
    q: int = 1,
    num_samples: int = 64,
    max_assignments: int = 256,
    seed: int | None = None,
    constraints: CandidateConstraints | None = None,
    variable_space: MixedVariableSpace | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Enumerate ordered fidelity/mask assignments and sample design batches.

    All rows share evaluation time and known context, but each row has its
    own fidelity and mask.
    Costs use the existing signed-gain convention. This finite Sobol search
    supports ordinary masked acquisitions, not one-shot auxiliary variables.
    Budget is checked without reservation or settlement.
    Scenario costs rank by expected cost and filter by reservation cost.
    """
    if isinstance(acquisition, OneShotAcquisitionFunction):
        raise NotImplementedError("One-shot acquisitions require a dedicated optimizer")
    if not hasattr(acquisition, "X_evaluation_mask"):
        raise TypeError("Expected a masked acquisition")
    if (
        bounds.ndim != 2
        or bounds.shape[0] != 2
        or not bounds.is_floating_point()
        or not torch.isfinite(bounds).all()
        or not (bounds[1] > bounds[0]).all()
        or type(time_dim) is not int
        or type(fidelity_dim) is not int
        or not 0 <= time_dim < bounds.shape[-1]
        or not 0 <= fidelity_dim < bounds.shape[-1]
        or time_dim == fidelity_dim
        or not math.isfinite(decision_time)
        or not math.isfinite(evaluation_time)
        or evaluation_time < decision_time
        or not bounds[0, time_dim] <= evaluation_time <= bounds[1, time_dim]
    ):
        raise ValueError("Invalid bounds or evaluation coordinates")
    d = bounds.shape[-1]
    fixed_dims = (time_dim, fidelity_dim, *context_indices)
    if len(set(fixed_dims)) != len(fixed_dims) or any(
        type(i) is not int or not 0 <= i < d for i in fixed_dims
    ):
        raise ValueError("Time, fidelity and context coordinates must be distinct and valid")
    if context is None:
        context = bounds.new_empty(0)
    if (
        context.shape != (len(context_indices),)
        or context.dtype != bounds.dtype
        or context.device != bounds.device
        or not torch.isfinite(context).all()
    ):
        raise ValueError("Expected aligned fixed context")
    dims = list(context_indices)
    if ((context < bounds[0, dims]) | (context > bounds[1, dims])).any():
        raise ValueError("Context outside bounds")
    m = acquisition.model.num_outputs
    if (output_costs is None) == (scenario_cost is None):
        raise ValueError("Provide exactly one fixed or scenario cost specification")
    if output_costs is None:
        output_costs = bounds.new_ones((len(fidelity_levels), m))
    if (
        fidelity_levels.ndim != 1
        or not len(fidelity_levels)
        or fidelity_levels.dtype != bounds.dtype
        or fidelity_levels.device != bounds.device
        or not torch.isfinite(fidelity_levels).all()
        or len(fidelity_levels.unique()) != len(fidelity_levels)
        or (fidelity_levels < bounds[0, fidelity_dim]).any()
        or (fidelity_levels > bounds[1, fidelity_dim]).any()
        or masks.ndim != 2
        or masks.shape[1] != m
        or not len(masks)
        or masks.dtype != torch.bool
        or masks.device != bounds.device
        or not masks.any(-1).all()
        or output_costs.shape != (len(fidelity_levels), m)
        or output_costs.dtype != bounds.dtype
        or output_costs.device != bounds.device
        or not torch.isfinite(output_costs).all()
        or (output_costs <= 0).any()
    ):
        raise ValueError("Invalid fidelity levels, masks or output costs")
    if any(type(n) is not int or n < 1 for n in (q, num_samples, max_assignments)):
        raise ValueError("Search counts must be positive integers")
    actions = tuple(product(range(len(fidelity_levels)), range(len(masks))))
    if len(actions) ** q > max_assignments:
        raise ValueError("Fidelity/mask assignments exceed max_assignments")
    if constraints is not None:
        validate_candidate_constraints(constraints, bounds=bounds, q=q)
    pool = _sample_fidelity_pool(
        bounds,
        variable_space=variable_space,
        time_dim=time_dim,
        evaluation_time=evaluation_time,
        fidelity_dim=fidelity_dim,
        fidelity_levels=fidelity_levels,
        context_indices=context_indices,
        context=context,
        num_samples=num_samples,
        q=q,
        seed=seed,
    )
    original = acquisition.X_evaluation_mask
    best = None
    try:
        with torch.no_grad():
            for assignment in product(actions, repeat=q):
                levels, indices = zip(*assignment, strict=True)
                mask = masks[list(indices)]
                costs = (output_costs[list(levels)] * mask).sum()
                if scenario_cost is None and not budget.can_afford(costs.item()):
                    continue
                candidates = pool.clone()
                candidates[..., fidelity_dim] = fidelity_levels[list(levels)]
                if constraints is not None:
                    candidates = candidates[candidate_is_feasible(candidates, constraints)]
                if not len(candidates):
                    continue
                selected = _best_affordable_batch(
                    acquisition, candidates, mask, costs, scenario_cost, budget
                )
                if selected is None:
                    continue
                index, score, reservation = selected
                if best is None or score.item() > best[2].item():
                    best = candidates[index], mask.clone(), score, reservation
    finally:
        acquisition.X_evaluation_mask = original
    if best is None:
        raise ValueError("No affordable feasible fidelity/mask batch")
    return best
