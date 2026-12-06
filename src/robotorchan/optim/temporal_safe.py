"""Fixed-time posterior safety screening for dynamic BO."""

from collections.abc import Sequence
from typing import Any

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.forecast_constraints import forecast_candidate_constraints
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
    forecast_scenarios: Tensor | None = None,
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
    Forecast scenarios enforce all-scenario input constraints and safety
    margins. The acquisition must independently aggregate scenario utility.
    """
    base = constraints or CandidateConstraints()
    if forecast_scenarios is not None:
        d = bounds.shape[-1]
        if (
            not context_indices
            or any(type(i) is not int or not 0 <= i < d for i in context_indices)
            or len(set(context_indices)) != len(context_indices)
            or time_dim % d in context_indices
            or forecast_scenarios.ndim != 2
            or not len(forecast_scenarios)
            or forecast_scenarios.shape[1] != len(context_indices)
            or forecast_scenarios.dtype != bounds.dtype
            or forecast_scenarios.device != bounds.device
            or not torch.isfinite(forecast_scenarios).all()
        ):
            raise ValueError("Invalid forecast safety scenarios")
        dims = list(context_indices)
        if (
            (forecast_scenarios < bounds[0, dims]) | (forecast_scenarios > bounds[1, dims])
        ).any():
            raise ValueError("Forecast context outside bounds")
        if context is None:
            context = forecast_scenarios[0]
        elif not torch.equal(context, forecast_scenarios[0]):
            raise ValueError("Context must match the first forecast scenario")
        if variable_space is not None:
            for row in forecast_scenarios:
                variable_space.validate_fixed_features(
                    dict(zip(context_indices, row.tolist(), strict=True))
                )

    def scenario_inputs(x: Tensor) -> tuple[Tensor, ...]:
        if forecast_scenarios is None:
            return (x,)
        inputs = []
        for scenario in forecast_scenarios:
            z = x.clone()
            z[..., list(context_indices)] = scenario
            inputs.append(z)
        return tuple(inputs)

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
    if forecast_scenarios is not None:
        combined = forecast_candidate_constraints(
            combined, tuple(context_indices), forecast_scenarios, include_nominal=False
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
    for inputs in scenario_inputs(candidate):
        _, safe = safety_confidence_bounds(safety_model, inputs, safety_constraints, beta=beta)
        if not bool(safe.all()):
            raise RuntimeError("Selected batch failed posterior safety recheck")
    return candidate, value
