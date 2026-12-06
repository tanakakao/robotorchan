"""BoTorch-native acquisition optimizer backends.

These functions deliberately preserve BoTorch's acquisition-optimization
vocabulary. They are thin delegation points used by robotorchan search
strategies and, later, by the convenience optimizer dispatcher.
"""

from __future__ import annotations

from typing import Any

from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.optim import optimize_acqf as botorch_optimize_acqf
from botorch.optim import optimize_acqf_mixed as botorch_optimize_acqf_mixed
from botorch.optim.initializers import TGenInitialConditions
from torch import Tensor

from robotorchan.optim.constraints.contracts import (
    CandidateConstraints,
    LinearConstraint,
    NonlinearConstraint,
    resolve_candidate_constraints,
)
from robotorchan.optim.constraints.validation import (
    validate_candidate_constraints,
    validate_nonlinear_initial_conditions,
)


def optimize_acqf_botorch(
    acq_function: AcquisitionFunction,
    bounds: Tensor,
    q: int,
    num_restarts: int,
    raw_samples: int | None,
    *,
    options: dict[str, Any] | None = None,
    constraints: CandidateConstraints | None = None,
    inequality_constraints: tuple[LinearConstraint, ...] | None = None,
    equality_constraints: tuple[LinearConstraint, ...] | None = None,
    nonlinear_inequality_constraints: tuple[NonlinearConstraint, ...] | None = None,
    nonlinear_equality_constraints: tuple[NonlinearConstraint, ...] | None = None,
    nonlinear_equality_tolerance: float = 1e-6,
    fixed_features: dict[int, float] | None = None,
    batch_initial_conditions: Tensor | None = None,
    sequential: bool = False,
    ic_generator: TGenInitialConditions | None = None,
    ic_gen_kwargs: dict[str, Any] | None = None,
) -> tuple[Tensor, Tensor]:
    """Delegate original-space acquisition optimization to BoTorch."""
    candidate_constraints = resolve_candidate_constraints(
        constraints,
        inequality_constraints=inequality_constraints,
        equality_constraints=equality_constraints,
        nonlinear_inequality_constraints=nonlinear_inequality_constraints,
        nonlinear_equality_constraints=nonlinear_equality_constraints,
        nonlinear_equality_tolerance=nonlinear_equality_tolerance,
    )
    validate_candidate_constraints(candidate_constraints, bounds=bounds, q=q, sequential=sequential)
    resolved_options = _options_for_nonlinear_constraints(
        options,
        candidate_constraints,
        batch_initial_conditions,
        ic_generator,
    )
    validate_nonlinear_initial_conditions(
        batch_initial_conditions,
        candidate_constraints,
        bounds=bounds,
        q=q,
    )
    return botorch_optimize_acqf(
        acq_function=acq_function,
        bounds=bounds,
        q=q,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        options=resolved_options,
        inequality_constraints=_linear_constraints_for_bounds(
            candidate_constraints.inequality_constraints, bounds
        ),
        equality_constraints=_linear_constraints_for_bounds(
            candidate_constraints.equality_constraints, bounds
        ),
        nonlinear_inequality_constraints=_or_none(
            candidate_constraints.nonlinear_inequality_constraints
        ),
        fixed_features=fixed_features,
        batch_initial_conditions=batch_initial_conditions,
        sequential=sequential,
        ic_generator=ic_generator,
        **({} if ic_gen_kwargs is None else ic_gen_kwargs),
    )


def optimize_acqf_mixed_botorch(
    acq_function: AcquisitionFunction,
    bounds: Tensor,
    q: int,
    num_restarts: int,
    fixed_features_list: list[dict[int, float]],
    raw_samples: int | None,
    *,
    options: dict[str, Any] | None = None,
    constraints: CandidateConstraints | None = None,
    inequality_constraints: tuple[LinearConstraint, ...] | None = None,
    equality_constraints: tuple[LinearConstraint, ...] | None = None,
    nonlinear_inequality_constraints: tuple[NonlinearConstraint, ...] | None = None,
    nonlinear_equality_constraints: tuple[NonlinearConstraint, ...] | None = None,
    nonlinear_equality_tolerance: float = 1e-6,
    batch_initial_conditions: Tensor | None = None,
    ic_generator: TGenInitialConditions | None = None,
    ic_gen_kwargs: dict[str, Any] | None = None,
) -> tuple[Tensor, Tensor]:
    """Delegate enumerated mixed-space acquisition optimization to BoTorch."""
    candidate_constraints = resolve_candidate_constraints(
        constraints,
        inequality_constraints=inequality_constraints,
        equality_constraints=equality_constraints,
        nonlinear_inequality_constraints=nonlinear_inequality_constraints,
        nonlinear_equality_constraints=nonlinear_equality_constraints,
        nonlinear_equality_tolerance=nonlinear_equality_tolerance,
    )
    validate_candidate_constraints(candidate_constraints, bounds=bounds, q=q)
    if q > 1 and any(
        indices.ndim == 2
        for indices, _, _ in (
            *candidate_constraints.inequality_constraints,
            *candidate_constraints.equality_constraints,
        )
    ):
        raise ValueError(
            "BoTorch mixed q-batch optimization does not support inter-point "
            "linear constraints during sequential candidate generation."
        )
    if any(
        not is_intrapoint
        for _, is_intrapoint in candidate_constraints.nonlinear_inequality_constraints
    ):
        raise ValueError(
            "BoTorch mixed acquisition optimization does not support "
            "inter-point nonlinear constraints."
        )
    resolved_options = _options_for_nonlinear_constraints(
        options,
        candidate_constraints,
        batch_initial_conditions,
        ic_generator,
    )
    validate_nonlinear_initial_conditions(
        batch_initial_conditions,
        candidate_constraints,
        bounds=bounds,
        q=1 if q > 1 else q,
    )
    return botorch_optimize_acqf_mixed(
        acq_function=acq_function,
        bounds=bounds,
        q=q,
        num_restarts=num_restarts,
        fixed_features_list=fixed_features_list,
        raw_samples=raw_samples,
        options=resolved_options,
        inequality_constraints=_linear_constraints_for_bounds(
            candidate_constraints.inequality_constraints, bounds
        ),
        equality_constraints=_linear_constraints_for_bounds(
            candidate_constraints.equality_constraints, bounds
        ),
        nonlinear_inequality_constraints=_or_none(
            candidate_constraints.nonlinear_inequality_constraints
        ),
        batch_initial_conditions=batch_initial_conditions,
        ic_generator=ic_generator,
        ic_gen_kwargs=ic_gen_kwargs,
    )


def _options_for_nonlinear_constraints(
    options: dict[str, Any] | None,
    constraints: CandidateConstraints,
    batch_initial_conditions: Tensor | None,
    ic_generator: TGenInitialConditions | None,
) -> dict[str, Any] | None:
    if not constraints.has_nonlinear_constraints:
        return None if options is None else dict(options)
    if batch_initial_conditions is None and ic_generator is None:
        raise ValueError(
            "Nonlinear candidate constraints require feasible batch_initial_conditions "
            "or an ic_generator."
        )
    resolved = {} if options is None else dict(options)
    resolved.setdefault("batch_limit", 1)
    return resolved


def _linear_constraints_for_bounds(
    constraints: tuple[LinearConstraint, ...], bounds: Tensor
) -> list[LinearConstraint] | None:
    """Align linear constraints to candidate dtype and device without mutation."""
    return [
        (indices.to(device=bounds.device), coefficients.to(bounds), rhs)
        for indices, coefficients, rhs in constraints
    ] or None


def _or_none(values: tuple[Any, ...]) -> list[Any] | None:
    return list(values) if values else None
