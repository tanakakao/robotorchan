"""Fixed-time posterior safety screening for dynamic BO."""

from collections.abc import Sequence
from typing import Any

from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.semantics.constraints import ContinuousConstraint
from robotorchan.semantics.safety_bounds import safety_confidence_bounds


def optimize_temporal_safe_acqf(
    acquisition: AcquisitionFunction,
    safety_model: object,
    bounds: Tensor,
    safety_constraints: Sequence[ContinuousConstraint],
    *,
    decision_time: float,
    target_time: float,
    time_dim: int = 0,
    context_indices: tuple[int, ...] = (),
    context: Tensor | None = None,
    variable_space: MixedVariableSpace | None = None,
    constraints: CandidateConstraints | None = None,
    q: int = 1,
    beta: float = 4.0,
    **optimizer_kwargs: Any,
) -> tuple[Tensor, Tensor]:
    """Screen all batch points at target time using finite Sobol search.

    Models must be trained on information available at decision time.
    This is a posterior confidence screening rule, not a safety guarantee
    under arbitrary drift. No feasible sampled batch means search failure.
    """
    base = constraints or CandidateConstraints()

    def safety_margin(x: Tensor) -> Tensor:
        margins, _ = safety_confidence_bounds(
            safety_model, x.unsqueeze(0), safety_constraints, beta=beta
        )
        return margins.amin()

    combined = CandidateConstraints(
        inequality_constraints=base.inequality_constraints,
        equality_constraints=base.equality_constraints,
        nonlinear_inequality_constraints=(
            *base.nonlinear_inequality_constraints,
            (safety_margin, True),
        ),
        nonlinear_equality_constraints=base.nonlinear_equality_constraints,
        nonlinear_equality_tolerance=base.nonlinear_equality_tolerance,
    )
    candidate, value = optimize_acqf_at_time(
        acquisition,
        bounds,
        decision_time=decision_time,
        target_time=target_time,
        time_dim=time_dim,
        context_indices=context_indices,
        context=context,
        variable_space=variable_space,
        constraints=combined,
        q=q,
        optimizer="sobol",
        **optimizer_kwargs,
    )
    _, safe = safety_confidence_bounds(
        safety_model, candidate, safety_constraints, beta=beta
    )
    if not bool(safe.all()):
        raise RuntimeError("Selected batch failed posterior safety recheck")
    return candidate, value
