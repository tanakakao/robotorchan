"""All-scenario feasibility for shared forecast-aware decisions."""

import torch
from torch import Tensor

from robotorchan.optim.constraints.contracts import CandidateConstraints


def forecast_candidate_constraints(
    constraints: CandidateConstraints,
    context_indices: tuple[int, ...],
    scenarios: Tensor,
    *,
    include_nominal: bool = True,
) -> CandidateConstraints:
    """Enforce each forecast scenario, optionally retaining nominal constraints.

    Linear constraints are mapped exactly by substituting fixed context
    values into their right-hand sides. Nonlinear constraints are composed
    with the same substitution, preserving pointwise or joint semantics.
    Disable include_nominal when the fixed placeholder is a forecast scenario;
    retaining the original constraints is then redundant and can conflict
    with mixed-space validation of categorical context coordinates.
    """
    if (
        not context_indices
        or len(set(context_indices)) != len(context_indices)
        or any(type(i) is not int or i < 0 for i in context_indices)
        or scenarios.ndim != 2
        or not len(scenarios)
        or scenarios.shape[1] != len(context_indices)
        or not scenarios.is_floating_point()
        or not torch.isfinite(scenarios).all()
    ):
        raise ValueError("Expected finite scenarios and unique context coordinates")
    inequalities = list(constraints.inequality_constraints) if include_nominal else []
    equalities = list(constraints.equality_constraints) if include_nominal else []
    nonlinear = list(constraints.nonlinear_inequality_constraints) if include_nominal else []
    for scenario in scenarios:
        fixed = dict(zip(context_indices, scenario.tolist(), strict=True))
        for source, destination in (
            (constraints.inequality_constraints, inequalities),
            (constraints.equality_constraints, equalities),
        ):
            for indices, coefficients, rhs in source:
                dims = indices if indices.ndim == 1 else indices[:, 1]
                keep = dims.new_tensor([int(dim) not in fixed for dim in dims]).bool()
                shift = sum(
                    float(coef) * fixed[int(dim)]
                    for dim, coef in zip(dims, coefficients, strict=True)
                    if int(dim) in fixed
                )
                if keep.any():
                    destination.append(
                        (indices[keep], coefficients[keep.to(coefficients.device)], rhs - shift)
                    )
                elif (source is constraints.equality_constraints and abs(rhs - shift) > 1e-6) or (
                    source is constraints.inequality_constraints and rhs - shift > 1e-6
                ):
                    raise ValueError("Forecast scenario violates a context-only constraint")
        for function, intra in constraints.nonlinear_inequality_constraints:

            def composed(x: Tensor, fn=function, values=scenario) -> Tensor:
                candidate = x.clone()
                candidate[..., list(context_indices)] = values.to(x)
                return fn(candidate)

            nonlinear.append((composed, intra))
    return CandidateConstraints(
        inequality_constraints=tuple(inequalities),
        equality_constraints=tuple(equalities),
        nonlinear_inequality_constraints=tuple(nonlinear),
    )
