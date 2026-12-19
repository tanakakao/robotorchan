"""Analytic and native-model checks for global sensitivity estimators."""

import math

import pytest
import torch
from botorch.models import SingleTaskGP
from torch.distributions import Independent, MultivariateNormal, Uniform

from robotorchan.sensitivity import morris_indices, sobol_indices


def _uniform(d: int, low: float = 0.0, high: float = 1.0) -> Independent:
    return Independent(
        Uniform(
            torch.full((d,), low, dtype=torch.double),
            torch.full((d,), high, dtype=torch.double),
        ),
        1,
    )


@pytest.mark.parametrize("method,tolerance", [("qmc", 0.02), ("mc", 0.07)])
def test_sobol_additive(method, tolerance):
    result = sobol_indices(
        lambda x: x[:, 0] + 2 * x[:, 1],
        _uniform(3),
        n_samples=16384,
        method=method,
        seed=21,
    )
    expected = torch.tensor([0.2, 0.8, 0.0], dtype=torch.double)
    torch.testing.assert_close(result.first_order, expected, atol=tolerance, rtol=0)
    torch.testing.assert_close(result.total_order, expected, atol=tolerance, rtol=0)
    assert result.n_evaluations == 16384 * 5


def test_sobol_pure_interaction():
    result = sobol_indices(
        lambda x: x[:, 0] * x[:, 1], _uniform(2, -1.0, 1.0), n_samples=8192, seed=7
    )
    torch.testing.assert_close(
        result.first_order, torch.zeros(2, dtype=torch.double), atol=0.02, rtol=0
    )
    torch.testing.assert_close(
        result.total_order, torch.ones(2, dtype=torch.double), atol=0.03, rtol=0
    )


def test_ishigami_reference():
    def ishigami(x):
        return x[:, 0].sin() + 7 * x[:, 1].sin().square() + 0.1 * x[:, 2].pow(4) * x[:, 0].sin()

    result = sobol_indices(ishigami, _uniform(3, -math.pi, math.pi), 32768, seed=13)
    first = torch.tensor([0.313905, 0.442411, 0.0], dtype=torch.double)
    total = torch.tensor([0.557589, 0.442411, 0.243684], dtype=torch.double)
    torch.testing.assert_close(result.first_order, first, atol=0.025, rtol=0)
    torch.testing.assert_close(result.total_order, total, atol=0.025, rtol=0)


def test_sobol_invalid_laws_and_constant():
    law = MultivariateNormal(torch.zeros(2), torch.tensor([[1.0, 0.4], [0.4, 1.0]]))
    with pytest.raises(ValueError, match="independent"):
        sobol_indices(lambda x: x.sum(-1), law)
    with pytest.raises(ValueError, match="positive finite"):
        sobol_indices(lambda x: torch.ones_like(x[:, 0]), _uniform(2), 32)
    with pytest.raises(ValueError, match="power of two"):
        sobol_indices(lambda x: x.sum(-1), _uniform(2), 33)


def test_morris_linear_physical_ranges():
    bounds = torch.tensor([[0.0, -1.0, 2.0], [2.0, 3.0, 5.0]], dtype=torch.double)
    result = morris_indices(lambda x: 3 * x[:, 0] - 2 * x[:, 1], bounds, seed=11)
    expected = bounds.new_tensor([6.0, -8.0, 0.0])
    torch.testing.assert_close(result.mu, expected)
    torch.testing.assert_close(result.mu_star, expected.abs())
    torch.testing.assert_close(result.sigma, torch.zeros_like(expected), atol=1e-12, rtol=0)
    assert result.n_evaluations == 32 * 4


def test_morris_interaction_and_reproducibility():
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)

    def response(x):
        return x[:, 0] * x[:, 1]

    state = torch.random.get_rng_state()
    a = morris_indices(response, bounds, n_trajectories=128, seed=3)
    b = morris_indices(response, bounds, n_trajectories=128, seed=3)
    assert torch.equal(a.elementary_effects, b.elementary_effects)
    assert torch.equal(state, torch.random.get_rng_state())
    assert (a.sigma > 0).all()
    assert ((a.elementary_effects >= 0) & (a.elementary_effects <= 1 + 1e-12)).all()
    with pytest.raises(ValueError, match="even"):
        morris_indices(response, bounds, num_levels=5)


def test_native_gp_and_output_selection():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(x, x.sin())
    model.eval()
    s = sobol_indices(model, _uniform(1), 512, seed=4)
    torch.testing.assert_close(s.first_order, x.new_ones(1), atol=0.03, rtol=0)
    torch.testing.assert_close(s.total_order, x.new_ones(1), atol=0.03, rtol=0)
    bounds = x.new_tensor([[0.0], [1.0]])
    m = morris_indices(model, bounds, seed=5)
    assert m.mu_star.shape == (1,)
    assert (m.mu_star > 0).all()
    selected = sobol_indices(
        lambda z: torch.stack([z[:, 0], z[:, 1]], -1),
        _uniform(2),
        1024,
        seed=6,
        output_index=1,
    )
    torch.testing.assert_close(
        selected.total_order, x.new_tensor([0.0, 1.0]), atol=0.03, rtol=0
    )
