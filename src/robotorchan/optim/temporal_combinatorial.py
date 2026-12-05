"""Finite-design optimization at an exogenous evaluation time."""

import math
from itertools import islice, permutations

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.constraints.evaluation import candidate_is_feasible
from robotorchan.optim.constraints.validation import validate_candidate_constraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace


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
            matches = (
                choices[:, None, list(decisions)] == archive[None, :, list(decisions)]
            ).all(dim=-1)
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
