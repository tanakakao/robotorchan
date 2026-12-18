"""Constraint evaluation helpers for derivative-free optimizer backends."""

from __future__ import annotations

from math import isfinite

import torch
from torch import Tensor

from robotorchan.optim.constraints.contracts import CandidateConstraints, LinearConstraint


def candidate_constraint_violation(
    candidates: Tensor,
    constraints: CandidateConstraints | None,
    *,
    equality_tolerance: float = 1e-6,
) -> Tensor:
    """Return non-negative total violation for each candidate q-batch."""
    if not isfinite(equality_tolerance) or equality_tolerance < 0:
        raise ValueError("equality_tolerance must be finite and non-negative.")
    if candidates.ndim < 2:
        raise ValueError("candidates must end in [q, d].")
    if not candidates.is_floating_point() or not torch.isfinite(candidates).all():
        raise ValueError("candidates must contain finite floating-point values.")
    batch_shape = candidates.shape[:-2]
    violation = torch.zeros(batch_shape, dtype=candidates.dtype, device=candidates.device)
    if constraints is None:
        return violation
    for constraint in constraints.inequality_constraints:
        indices, coefficients, rhs = constraint
        if indices.ndim == 1:
            coefficients = coefficients.to(device=candidates.device, dtype=candidates.dtype)
            residual = (candidates[..., indices.to(candidates.device)] * coefficients).sum(
                dim=-1
            ) - rhs
            _validate_linear_residual(residual)
            violation = violation + torch.relu(-residual).sum(dim=-1)
        else:
            residual = _linear_residual(candidates, constraint)
            _validate_linear_residual(residual)
            violation = violation + torch.relu(-residual)
    for constraint in constraints.equality_constraints:
        indices, coefficients, rhs = constraint
        if indices.ndim == 1:
            coefficients = coefficients.to(device=candidates.device, dtype=candidates.dtype)
            residual = (candidates[..., indices.to(candidates.device)] * coefficients).sum(
                dim=-1
            ) - rhs
            _validate_linear_residual(residual)
            violation = violation + torch.relu(residual.abs() - equality_tolerance).sum(dim=-1)
        else:
            residual = _linear_residual(candidates, constraint)
            _validate_linear_residual(residual)
            violation = violation + torch.relu(residual.abs() - equality_tolerance)
    for callable_, is_intrapoint in constraints.nonlinear_inequality_constraints:
        if is_intrapoint:
            values = _evaluate_intrapoint_callable(callable_, candidates)
            violation = violation + torch.relu(-values).sum(dim=-1)
        else:
            values = _evaluate_interpoint_callable(callable_, candidates)
            violation = violation + torch.relu(-values)
    if not torch.isfinite(violation).all():
        raise FloatingPointError("Total constraint violation is not finite.")
    return violation


def _validate_linear_residual(residual: Tensor) -> None:
    if not torch.isfinite(residual).all():
        raise FloatingPointError("Linear constraint residual is not finite.")


def feasibility_first_ranks(values: Tensor, violation: Tensor) -> Tensor:
    """Return ordinal scores implementing Deb-style feasibility-first ordering."""
    if values.shape != violation.shape:
        raise ValueError("values and violation must have the same shape.")
    if values.ndim != 1:
        raise ValueError("values and violation must be one-dimensional.")

    feasible = violation <= 0
    feasible_indices = torch.nonzero(feasible, as_tuple=False).flatten()
    infeasible_indices = torch.nonzero(~feasible, as_tuple=False).flatten()

    if feasible_indices.numel():
        feasible_order = feasible_indices[
            torch.argsort(values[feasible_indices], descending=True, stable=True)
        ]
    else:
        feasible_order = feasible_indices
    if infeasible_indices.numel():
        infeasible_order = infeasible_indices[
            torch.argsort(violation[infeasible_indices], stable=True)
        ]
    else:
        infeasible_order = infeasible_indices

    order = torch.cat([feasible_order, infeasible_order])
    ranks = torch.empty_like(values)
    ranks[order] = torch.arange(order.numel(), 0, -1, dtype=values.dtype, device=values.device)
    return ranks


def is_better_feasible_candidate(
    value: Tensor,
    violation: Tensor,
    best_value: Tensor | None,
    best_violation: Tensor | None,
) -> bool:
    if best_value is None or best_violation is None:
        return True
    feasible = bool(violation <= 0)
    best_feasible = bool(best_violation <= 0)
    if feasible != best_feasible:
        return feasible
    if feasible:
        return bool(value > best_value)
    if violation != best_violation:
        return bool(violation < best_violation)
    return bool(value > best_value)


def candidate_is_feasible(
    candidates: Tensor,
    constraints: CandidateConstraints | None,
    *,
    equality_tolerance: float = 1e-6,
) -> Tensor:
    """Return feasibility for each candidate q-batch."""
    return (
        candidate_constraint_violation(
            candidates, constraints, equality_tolerance=equality_tolerance
        )
        <= 0
    )


def _linear_residual(candidates: Tensor, constraint: LinearConstraint) -> Tensor:
    indices, coefficients, rhs = constraint
    indices = indices.to(device=candidates.device)
    coefficients = coefficients.to(device=candidates.device, dtype=candidates.dtype)
    if indices.ndim == 1:
        selected = candidates[..., indices]
        return (selected * coefficients).sum(dim=-1).amin(dim=-1) - rhs
    if indices.ndim == 2 and indices.shape[-1] == 2:
        q_indices, d_indices = indices.long().unbind(dim=-1)
        q, d = candidates.shape[-2:]
        # Validate both axes before flattening so an invalid coordinate cannot
        # accidentally alias a different valid point or feature.
        if ((q_indices < 0) | (q_indices >= q) | (d_indices < 0) | (d_indices >= d)).any():
            raise IndexError("Inter-point linear constraint index is out of range.")
        flat_indices = q_indices * d + d_indices
        values = candidates.flatten(-2).index_select(-1, flat_indices)
        return (values * coefficients).sum(dim=-1) - rhs
    raise ValueError("Linear constraint indices must be one- or two-dimensional.")


def _evaluate_intrapoint_callable(callable_, candidates: Tensor) -> Tensor:
    flat = candidates.reshape(-1, candidates.shape[-1])
    values = [validate_nonlinear_value(callable_(candidate), candidate) for candidate in flat]
    return torch.stack(values).reshape(candidates.shape[:-1])


def _evaluate_interpoint_callable(callable_, candidates: Tensor) -> Tensor:
    if candidates.ndim == 2:
        return validate_nonlinear_value(callable_(candidates), candidates)
    flat = candidates.reshape(-1, candidates.shape[-2], candidates.shape[-1])
    values = [validate_nonlinear_value(callable_(candidate), candidate) for candidate in flat]
    return torch.stack(values).reshape(candidates.shape[:-2])


def validate_nonlinear_value(value: object, candidate: Tensor) -> Tensor:
    """Validate the shared scalar, dtype, device and finiteness contract."""
    if not isinstance(value, Tensor):
        raise TypeError("Nonlinear candidate constraint callable must return a Tensor.")
    if value.numel() != 1:
        raise ValueError("Nonlinear candidate constraint callable must return a scalar Tensor.")
    if value.device != candidate.device:
        raise ValueError("Nonlinear candidate constraint callable must preserve candidate device.")
    if value.dtype != candidate.dtype:
        raise ValueError(
            "Nonlinear candidate constraint values must use the same dtype as candidates."
        )
    if not torch.isfinite(value).all():
        raise ValueError("Nonlinear candidate constraint values must be finite.")
    return value.reshape(())
