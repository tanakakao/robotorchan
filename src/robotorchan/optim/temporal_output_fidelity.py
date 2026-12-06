"""Finite output-specific fidelity search with shared physical designs."""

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


def optimize_temporal_output_fidelity(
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
    num_samples: int = 32,
    max_assignments: int = 256,
    seed: int | None = None,
    constraints: CandidateConstraints | None = None,
    variable_space: MixedVariableSpace | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return shared designs, paid masks, per-output fidelities, score and reservation cost.

    The returned design fidelity column is a placeholder (first level).
    Unselected output fidelities are NaN. Each selected output is evaluated
    on a one-hot masked row with its actual fidelity. Input constraints apply
    to the expanded rows, not the shared design placeholders; interpoint
    constraints are unsupported because the number of expanded rows varies.
    Time and known context are shared by all physical and expanded rows.
    Scenario costs rank by expected cost and filter by reservation cost.
    """
    if isinstance(acquisition, OneShotAcquisitionFunction):
        raise NotImplementedError("One-shot acquisitions are unsupported")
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
        raise ValueError("Invalid evaluation coordinates")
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
        masks.ndim != 2
        or masks.shape[1] != m
        or not len(masks)
        or masks.dtype != torch.bool
        or masks.device != bounds.device
        or not masks.any(-1).all()
        or fidelity_levels.ndim != 1
        or not len(fidelity_levels)
        or fidelity_levels.dtype != bounds.dtype
        or fidelity_levels.device != bounds.device
        or not torch.isfinite(fidelity_levels).all()
        or len(fidelity_levels.unique()) != len(fidelity_levels)
        or (fidelity_levels < bounds[0, fidelity_dim]).any()
        or (fidelity_levels > bounds[1, fidelity_dim]).any()
        or (fidelity_levels < 0).any()
        or (fidelity_levels > 1).any()
        or output_costs.shape != (len(fidelity_levels), m)
        or output_costs.dtype != bounds.dtype
        or output_costs.device != bounds.device
        or not torch.isfinite(output_costs).all()
        or (output_costs <= 0).any()
    ):
        raise ValueError("Invalid masks, fidelity levels or costs")
    if any(type(n) is not int or n < 1 for n in (q, num_samples, max_assignments)):
        raise ValueError("Search counts must be positive integers")
    count = sum(len(fidelity_levels) ** int(mask.sum()) for mask in masks)
    if count**q > max_assignments:
        raise ValueError("Output fidelity assignments exceed max_assignments")
    if constraints is not None:
        linear = (*constraints.inequality_constraints, *constraints.equality_constraints)
        if any(indices.ndim != 1 for indices, _, _ in linear) or any(
            not intra
            for _, intra in (
                *constraints.nonlinear_inequality_constraints,
                *constraints.nonlinear_equality_constraints,
            )
        ):
            raise NotImplementedError("Interpoint constraints on expanded rows are unsupported")
        validate_candidate_constraints(constraints, bounds=bounds, q=1)
    actions = []
    for mask in masks:
        outputs = torch.where(mask)[0].tolist()
        for levels in product(range(len(fidelity_levels)), repeat=len(outputs)):
            fidelity = bounds.new_full((m,), torch.nan)
            fidelity[outputs] = fidelity_levels[list(levels)]
            cost = output_costs[list(levels), outputs].sum()
            actions.append((mask, fidelity, cost))
    if variable_space is None:
        pool = sample_candidate_batches(bounds, num_samples, q, seed=seed)
    else:
        if not torch.equal(variable_space.bounds, bounds):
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
    pool[..., dims] = context
    pool[..., fidelity_dim] = fidelity_levels[0]
    original = acquisition.X_evaluation_mask
    best = None
    try:
        with torch.no_grad():
            for assignment in product(actions, repeat=q):
                mask = torch.stack([action[0] for action in assignment])
                fidelity = torch.stack([action[1] for action in assignment])
                cost = torch.stack([action[2] for action in assignment]).sum()
                if scenario_cost is None and not budget.can_afford(cost.item()):
                    continue
                rows, outputs = torch.where(mask)
                expanded = pool[:, rows, :].clone()
                expanded[..., fidelity_dim] = fidelity[rows, outputs]
                expanded_mask = torch.eye(m, dtype=torch.bool, device=bounds.device)[outputs]
                valid = candidate_is_feasible(expanded, constraints)
                if not valid.any():
                    continue
                candidates = expanded[valid]
                designs = pool[valid]
                expected = reservation = cost.expand(len(candidates))
                if scenario_cost is not None:
                    estimate = scenario_cost(candidates, expanded_mask)
                    expected, reservation = estimate.expected, estimate.reservation
                affordable = reservation <= budget.remaining
                if not affordable.any():
                    continue
                candidates = candidates[affordable]
                designs = designs[affordable]
                expected, reservation = expected[affordable], reservation[affordable]
                acquisition.X_evaluation_mask = expanded_mask
                utility = acquisition(candidates)
                if utility.shape != (len(candidates),) or not torch.isfinite(utility).all():
                    raise ValueError("Expected finite scalar utility per design batch")
                scores = torch.where(utility >= 0, utility / expected, utility * expected)
                index = scores.argmax()
                score = scores[index]
                if best is None or score.item() > best[3].item():
                    best = designs[index], mask.clone(), fidelity, score, reservation[index]
    finally:
        acquisition.X_evaluation_mask = original
    if best is None:
        raise ValueError("No affordable feasible output fidelity batch")
    return best
