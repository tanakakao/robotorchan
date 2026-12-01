"""Finite-pool Thompson sampling at an exogenous evaluation time."""

import math

import torch
from botorch.acquisition.objective import GenericMCObjective
from botorch.models.model import Model
from torch import Tensor

from robotorchan.acquisition.sampling.thompson import select_thompson_candidates
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.constraints.evaluation import candidate_is_feasible
from robotorchan.optim.constraints.validation import validate_candidate_constraints


def select_dynamic_thompson_candidates(
    model: Model,
    choices: Tensor,
    *,
    decision_time: float,
    target_time: float,
    time_dim: int = 0,
    q: int = 1,
    maximize: bool = True,
    constraints: CandidateConstraints | None = None,
) -> Tensor:
    """Sample distinct candidates from a caller-supplied same-time pool.

    Each draw preserves the joint latent posterior over all choices.
    Pool points must already satisfy variable-domain rules. Only
    pointwise constraints are supported, not inter-point q constraints.
    """
    if (
        choices.ndim != 2
        or not len(choices)
        or not choices.is_floating_point()
        or not torch.isfinite(choices).all()
        or type(time_dim) is not int
        or not 0 <= time_dim < choices.shape[-1]
        or type(q) is not int
        or q < 1
        or model.num_outputs != 1
    ):
        raise ValueError("Expected a finite scalar-model candidate pool and positive q")
    if not all(math.isfinite(t) for t in (decision_time, target_time)):
        raise ValueError("Decision and target times must be finite")
    if target_time < decision_time:
        raise ValueError("Target time cannot precede decision time")
    if not (choices[:, time_dim] == choices.new_tensor(target_time)).all():
        raise ValueError("All pool points must have the requested target time")
    choices = torch.unique(choices, dim=0)
    if constraints is not None:
        if any(
            indices.ndim != 1
            for indices, _, _ in (
                *constraints.inequality_constraints,
                *constraints.equality_constraints,
            )
        ) or any(
            not intra
            for _, intra in (
                *constraints.nonlinear_inequality_constraints,
                *constraints.nonlinear_equality_constraints,
            )
        ):
            raise ValueError("Thompson pool supports pointwise constraints only")
        if constraints.nonlinear_equality_constraints:
            raise NotImplementedError("Nonlinear equality constraints are not supported")
        bounds = torch.stack((choices.amin(0), choices.amax(0)))
        bounds[1] = torch.where(bounds[1] > bounds[0], bounds[1], bounds[0] + 1)
        validate_candidate_constraints(constraints, bounds=bounds, q=1)
        choices = choices[
            candidate_is_feasible(
                choices[:, None, :],
                constraints,
                equality_tolerance=constraints.nonlinear_equality_tolerance,
            )
        ]
    objective = None if maximize else GenericMCObjective(lambda samples, X=None: -samples[..., 0])
    return select_thompson_candidates(model, choices, num_samples=q, objective=objective)
