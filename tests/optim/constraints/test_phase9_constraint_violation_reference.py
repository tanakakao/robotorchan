"""Phase 9 reference for candidate-space constraint violation arithmetic."""

import pytest
import torch

from robotorchan.optim import CandidateConstraints
from robotorchan.optim.constraints.evaluation import (
    candidate_constraint_violation,
    candidate_is_feasible,
    feasibility_first_ranks,
)


def test_constraint_violation_matches_explicit_q_batch_reference() -> None:
    """Combine intra/interpoint linear, equality and nonlinear residuals."""
    candidates = torch.tensor(
        [
            [[0.2, 0.3], [0.7, 0.6]],
            [[0.8, 0.7], [0.9, 0.2]],
            [[0.4, 0.5], [0.6, 0.4]],
        ],
        dtype=torch.float64,
    )
    constraints = CandidateConstraints(
        inequality_constraints=(
            (torch.tensor([0, 1]), torch.tensor([1.0, 1.0]), 0.9),
            (torch.tensor([[0, 0], [1, 0]]), torch.tensor([1.0, -1.0]), -0.3),
        ),
        equality_constraints=((torch.tensor([1]), torch.tensor([1.0]), 0.5),),
        nonlinear_inequality_constraints=(
            (lambda x: x[0] * x[1] - 0.1, True),
            (lambda x: x[1, 0] - x[0, 0] - 0.1, False),
        ),
    )
    tolerance = 0.05
    expected = []
    for batch in candidates.tolist():
        first, second = batch
        intra_linear = sum(max(0.0, 0.9 - sum(point)) for point in batch)
        inter_linear = max(0.0, -0.3 - (first[0] - second[0]))
        equality = sum(max(0.0, abs(point[1] - 0.5) - tolerance) for point in batch)
        intra_nonlinear = sum(max(0.0, 0.1 - x * y) for x, y in batch)
        inter_nonlinear = max(0.0, 0.1 - (second[0] - first[0]))
        expected.append(intra_linear + inter_linear + equality + intra_nonlinear + inter_nonlinear)

    actual = candidate_constraint_violation(candidates, constraints, equality_tolerance=tolerance)
    torch.testing.assert_close(
        actual, torch.tensor(expected, dtype=torch.float64), atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        candidate_is_feasible(candidates, constraints, equality_tolerance=tolerance),
        actual == 0,
    )


def test_feasibility_first_ordering_ignores_infeasible_objective_advantage() -> None:
    """Feasible points rank by objective; infeasible points by violation."""
    values = torch.tensor([0.5, 100.0, 0.9, 200.0], dtype=torch.float64)
    violation = torch.tensor([0.0, 0.2, 0.0, 0.1], dtype=torch.float64)

    ranks = feasibility_first_ranks(values, violation)

    torch.testing.assert_close(ranks, torch.tensor([3.0, 1.0, 4.0, 2.0], dtype=torch.float64))


@pytest.mark.parametrize("interpoint", [False, True])
@pytest.mark.parametrize("equality", [False, True])
def test_linear_residual_overflow_is_not_feasibility(interpoint, equality):
    candidates = torch.full((2, 2, 1), 1e30, dtype=torch.float32)
    indices = torch.tensor([[0, 0], [1, 0]]) if interpoint else torch.tensor([0])
    coefficients = torch.full((indices.shape[0],), 1e20, dtype=torch.float32)
    entry = (indices, coefficients, 0.0)
    kwargs = {"equality_constraints" if equality else "inequality_constraints": (entry,)}
    constraints = CandidateConstraints(**kwargs)
    with pytest.raises(FloatingPointError, match="Linear constraint residual"):
        candidate_is_feasible(candidates, constraints)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_candidate_never_counts_as_feasible(invalid):
    candidates = torch.tensor([[invalid]], dtype=torch.double)
    with pytest.raises(ValueError, match="finite floating-point"):
        candidate_is_feasible(candidates, None)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_interpoint_vectorized_residual_preserves_values_and_gradients(dtype, noncontiguous):
    generator = torch.Generator().manual_seed(17)
    source = torch.rand(2, 3, 4, 5, dtype=dtype, generator=generator)
    candidates = source.transpose(-1, -2) if noncontiguous else source
    candidates.requires_grad_()
    indices = torch.tensor([[0, 0], [2, 3], [1, 2], [2, 3]], dtype=torch.int32)
    coefficients = candidates.new_tensor([1.5, -0.5, 2.0, 0.25])
    rhs = 10.0
    constraints = CandidateConstraints(inequality_constraints=((indices, coefficients, rhs),))
    actual = candidate_constraint_violation(candidates, constraints)
    residual = (
        sum(
            coefficient * candidates[..., int(q), int(d)]
            for (q, d), coefficient in zip(indices.tolist(), coefficients, strict=True)
        )
        - rhs
    )
    expected = (-residual).relu()
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual.sum(), candidates, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected.sum(), candidates)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("index", [[0, 3], [2, 0], [-1, 0], [0, -1]])
def test_interpoint_invalid_indices_cannot_alias_valid_flat_coordinates(index):
    candidates = torch.zeros(2, 3, dtype=torch.double)
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([index]), candidates.new_ones(1), 0.0),)
    )
    with pytest.raises(IndexError, match="out of range"):
        candidate_constraint_violation(candidates, constraints)
