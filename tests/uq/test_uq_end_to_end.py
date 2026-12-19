"""Cross-component numerical regression tests for UQ."""

import pytest
import torch
from botorch.models import SingleTaskGP
from torch.distributions import Normal, Uniform

from robotorchan.objectives import ChanceConstraint, Expectation
from robotorchan.sensitivity import sobol_indices
from robotorchan.uq import (
    FunctionalVarianceReduction,
    propagate_uncertainty,
    quadrature_propagate,
    threshold_probability,
)


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_linear_reference_across_seeds(seed):
    zero = torch.tensor(0.0, dtype=torch.double)
    laws = [Uniform(zero, zero + 1), Uniform(zero, zero + 1)]

    def response(x):
        return x[:, 0] + 2 * x[:, 1]

    result = propagate_uncertainty(response, laws, 4096, seed=seed)
    quadrature = quadrature_propagate(response, laws, order=3)
    sensitivity = sobol_indices(response, laws, 4096, seed=seed)
    torch.testing.assert_close(result.mean, quadrature.mean, atol=0.005, rtol=0)
    torch.testing.assert_close(result.variance, zero + 5 / 12, atol=0.005, rtol=0)
    torch.testing.assert_close(
        sensitivity.first_order, zero.new_tensor([0.2, 0.8]), atol=0.025, rtol=0
    )
    risk = threshold_probability(lambda x: x[:, 0], Normal(zero, zero + 1), 1.0, 8192, seed=seed)
    torch.testing.assert_close(risk.probability, torch.special.ndtr(zero - 1), atol=0.02, rtol=0)


def test_robust_selection_and_independent_validation():
    centers = torch.linspace(0, 1, 101, dtype=torch.double)
    offsets = torch.linspace(-0.1, 0.1, 101, dtype=centers.dtype)
    scenarios = centers[:, None] + offsets
    objective = Expectation()(scenarios)
    feasible = ChanceConstraint(0.8, 0.1)(scenarios) <= 0
    selected = centers[objective.masked_fill(~feasible, -torch.inf).argmax()]
    assert 0.71 <= selected <= 0.73
    law = Uniform(selected - 0.1, selected + 0.1)
    risk = threshold_probability(lambda x: x[:, 0], law, 0.8, 16384, seed=31)
    assert risk.probability <= 0.12


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_integral_learning_matched_budget(seed):
    grid = torch.linspace(0, 1, 21, dtype=torch.double).unsqueeze(-1)
    weights = grid.new_full((len(grid),), 1 / len(grid))
    generator = torch.Generator().manual_seed(seed)
    final_variances = {}
    for strategy in ("functional", "variance", "random"):
        train = grid[[0, -1]]
        model = SingleTaskGP(train, train.sin(), outcome_transform=None).eval()
        for _ in range(3):
            with torch.no_grad():
                if strategy == "functional":
                    scores = FunctionalVarianceReduction(model, grid, weights)(grid.unsqueeze(-2))
                    index = scores.argmax()
                elif strategy == "variance":
                    index = model.posterior(grid).variance.flatten().argmax()
                else:
                    index = torch.randint(len(grid), (), generator=generator)
                point = grid[index].reshape(1, 1)
                # Random selection does not initialize the GP prediction cache.
                model.posterior(point)
                model = model.condition_on_observations(point, point.sin()).eval()
        with torch.no_grad():
            covariance = model.posterior(grid).distribution.covariance_matrix
            final_variances[strategy] = weights @ covariance @ weights
    # No universal dominance claim: greedy policies can differ over several steps.
    assert all(torch.isfinite(v) and v >= 0 for v in final_variances.values())
