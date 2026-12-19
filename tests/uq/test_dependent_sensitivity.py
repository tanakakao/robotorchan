"""Analytic and sample-based tests of dependence-aware sensitivity."""

import math

import pytest
import torch
from botorch.models import SingleTaskGP
from torch.distributions import Independent, MultivariateNormal, Uniform

from robotorchan.sensitivity import hsic_indices, pawn_indices, shapley_effects


def _uniform(d, low=0.0, high=1.0):
    return Independent(
        Uniform(
            torch.full((d,), low, dtype=torch.double), torch.full((d,), high, dtype=torch.double)
        ),
        1,
    )


def test_correlated_gaussian_proxy_gets_shapley_share():
    loc = torch.tensor([1.0, -2.0], dtype=torch.double)
    covariance = loc.new_tensor([[1.0, 0.8], [0.8, 1.0]])
    law = MultivariateNormal(loc, covariance)
    result = shapley_effects(lambda x: x[:, 0], law, 8192, seed=12)
    # c({0})=1 and c({1})=rho**2, even though the response uses only x0.
    torch.testing.assert_close(
        result.coalition_values, loc.new_tensor([0, 1, 0.64, 1]), atol=0.02, rtol=0
    )
    torch.testing.assert_close(result.effects, loc.new_tensor([0.68, 0.32]), atol=0.02, rtol=0)
    torch.testing.assert_close(result.effects.sum(), loc.new_ones(()))
    assert result.n_evaluations == 8192 * 4


def test_correlated_linear_three_dimensional_reference():
    cov = torch.tensor([[1.0, 0.6, 0.2], [0.6, 1.0, 0.3], [0.2, 0.3, 1.0]], dtype=torch.double)
    w = cov.new_tensor([1.0, -0.5, 0.7])
    law = MultivariateNormal(cov.new_zeros(3), cov)
    result = shapley_effects(lambda x: x @ w, law, 8192, seed=3)
    cross = cov @ w
    variance = w @ cross
    costs = cov.new_zeros(8)
    for mask in range(1, 8):
        dims = [i for i in range(3) if mask & (1 << i)]
        c = cross[dims]
        costs[mask] = c @ torch.linalg.solve(cov[dims][:, dims], c) / variance
    expected = cov.new_zeros(3)
    for i in range(3):
        for mask in range(8):
            if not mask & (1 << i):
                expected[i] += (costs[mask | (1 << i)] - costs[mask]) / (
                    3 * math.comb(2, mask.bit_count())
                )
    torch.testing.assert_close(result.coalition_values, costs, atol=0.03, rtol=0)
    torch.testing.assert_close(result.effects, expected, atol=0.03, rtol=0)


def test_independent_interaction_and_guards():
    law = _uniform(2, -1.0, 1.0)

    def response(x):
        return x[:, 0] * x[:, 1]

    first = shapley_effects(response, law, 4096, seed=19)
    second = shapley_effects(response, law, 4096, seed=19)
    torch.testing.assert_close(
        first.effects, torch.full((2,), 0.5, dtype=torch.double), atol=0.03, rtol=0
    )
    assert torch.equal(first.effects, second.effects)
    with pytest.raises(ValueError, match="positive finite"):
        shapley_effects(lambda x: torch.ones_like(x[:, 0]), law, 32)
    with pytest.raises(ValueError, match="max_evaluations"):
        shapley_effects(response, law, 32, max_evaluations=64)


def test_pawn_and_hsic_nonlinear_relevance():
    def response(x):
        return (x[:, 0] - 0.5).square()

    law = _uniform(2)
    pawn = pawn_indices(response, law, 2048, seed=7)
    hsic = hsic_indices(response, law, 1024, seed=7)
    assert pawn.median[0] > 0.25
    assert pawn.median[1] < 0.08
    assert hsic.normalized[0] > 0.15
    assert hsic.normalized[1] < 0.03
    assert (pawn.bin_counts.sum(dim=-1) == 2048).all()
    assert torch.isfinite(hsic.hsic).all()


def test_empirical_ties_constant_coordinate_and_output_selection():
    x = torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=torch.double)

    def response(z):
        return z.flip(-1)

    pawn = pawn_indices(response, x, n_bins=4, output_index=1)
    hsic = hsic_indices(response, x, output_index=1)
    torch.testing.assert_close(pawn.median, x.new_tensor([0.5, 0.0]))
    torch.testing.assert_close(hsic.normalized, x.new_tensor([1.0, 0.0]))
    assert pawn.bin_counts[0].tolist() == [2, 2, 0, 0]
    assert pawn.bin_counts[1].tolist() == [4, 0, 0, 0]
    assert torch.isnan(pawn.distances[0, 2:]).all()
    with pytest.raises(ValueError, match="nonconstant"):
        hsic_indices(response, x, output_index=0)
    with pytest.raises(ValueError, match="max_samples"):
        hsic_indices(response, x, output_index=1, max_samples=3)


def test_native_gp_and_correlated_sample_law():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(x, x.sin()).eval()
    law = _uniform(1)
    shapley = shapley_effects(model, law, 32, seed=7)
    pawn = pawn_indices(model, law, 128, seed=7)
    hsic = hsic_indices(model, law, 128, seed=7)
    torch.testing.assert_close(shapley.effects, x.new_ones(1))
    assert pawn.median[0] > 0.3
    assert hsic.normalized[0] > 0.8
    correlated = MultivariateNormal(x.new_zeros(2), x.new_tensor([[1, 0.9], [0.9, 1]]))
    pawn = pawn_indices(lambda z: z[:, 0], correlated, 1024, seed=2)
    assert pawn.median[1] > 0.2
