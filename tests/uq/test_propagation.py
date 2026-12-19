"""Analytic moment and native posterior contract tests."""

import pytest
import torch
from botorch.models import SingleTaskGP
from torch.distributions import Independent, MultivariateNormal, Normal, Uniform

from robotorchan.uq import propagate_uncertainty, sample_inputs


@pytest.mark.parametrize("method,tolerance", [("mc", 0.15), ("qmc", 0.025)])
def test_correlated_linear_moments(method, tolerance):
    mean = torch.tensor([1.0, 2.0], dtype=torch.double)
    cov = torch.tensor([[2.0, 0.7], [0.7, 1.0]], dtype=torch.double)
    weights = torch.tensor([2.0, -1.0], dtype=torch.double)
    law = MultivariateNormal(mean, cov)
    result = propagate_uncertainty(
        lambda x: x @ weights, law, n_samples=16384, method=method, seed=19
    )
    torch.testing.assert_close(result.mean, mean @ weights, atol=tolerance, rtol=0)
    torch.testing.assert_close(result.variance, weights @ cov @ weights, rtol=tolerance, atol=0)
    assert result.inputs.shape == (16384, 2)


@pytest.mark.parametrize("method", ["mc", "qmc"])
def test_seeded_marginals(method):
    law = [
        Normal(torch.tensor(0.0, dtype=torch.double), 1.0),
        Uniform(torch.tensor(2.0, dtype=torch.double), 3.0),
    ]
    state = torch.random.get_rng_state()
    a = sample_inputs(law, 1024, method=method, seed=7)
    b = sample_inputs(law, 1024, method=method, seed=7)
    assert torch.equal(a, b)
    assert torch.equal(state, torch.random.get_rng_state())
    assert ((a[:, 1] >= 2) & (a[:, 1] <= 3)).all()


def test_independent_vector():
    law = Independent(Normal(torch.zeros(3), torch.ones(3)), 1)
    x = sample_inputs(law, 4096, seed=8)
    torch.testing.assert_close(x.mean(0), torch.zeros(3), atol=0.01, rtol=0)
    torch.testing.assert_close(x.var(0), torch.ones(3), atol=0.02, rtol=0)


def test_explicit_samples_and_output_selection():
    x = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.double)
    result = propagate_uncertainty(lambda z: torch.cat([z, 2 * z], -1), x, output_index=1)
    torch.testing.assert_close(result.values, 2 * x[:, 0])
    torch.testing.assert_close(result.variance, torch.tensor(8 / 3, dtype=x.dtype))
    assert result.inputs is x


def test_native_gp_posterior_mean():
    train_x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(train_x, train_x.sin())
    model.eval()
    x = torch.linspace(0.1, 0.9, 17, dtype=torch.double).unsqueeze(-1)
    with torch.no_grad():
        expected = model.posterior(x).mean.squeeze(-1)
    result = propagate_uncertainty(model, x, batch_size=5)
    torch.testing.assert_close(result.values, expected)
    torch.testing.assert_close(result.mean, expected.mean())
    torch.testing.assert_close(result.variance, expected.var(unbiased=False))


def test_invalid_inputs():
    law = Normal(0.0, 1.0)
    with pytest.raises(ValueError, match="power of two"):
        sample_inputs(law, 10)
    with pytest.raises(ValueError, match="method"):
        sample_inputs(law, 8, method="invalid")
    with pytest.raises(ValueError, match="finite"):
        propagate_uncertainty(lambda x: x, torch.tensor([[0.0], [float("nan")]]))
    with pytest.raises(ValueError, match="output_index"):
        propagate_uncertainty(lambda x: x, torch.ones(4, 2))
