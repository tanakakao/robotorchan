"""Analytic references for weighted propagation, quadrature and polynomial chaos."""

import pytest
import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import RBFKernel, ScaleKernel
from torch.distributions import MultivariateNormal, Normal, Uniform

from robotorchan.uq import (
    analytic_gp_propagate,
    polynomial_chaos,
    propagate_uncertainty,
    quadrature_propagate,
    quadrature_rule,
)


def test_weighted_scenarios_and_quantiles():
    x = torch.tensor([[0.0], [2.0], [4.0]], dtype=torch.double)
    result = propagate_uncertainty(
        lambda z: z[:, 0], x, weights=x.new_tensor([1, 3, 0]), quantile_levels=[0.25, 0.5, 0.9]
    )
    torch.testing.assert_close(result.mean, x.new_tensor(1.5))
    torch.testing.assert_close(result.variance, x.new_tensor(0.75))
    torch.testing.assert_close(result.quantiles, x.new_tensor([0.0, 2.0, 2.0]))
    torch.testing.assert_close(result.weights, x.new_tensor([0.25, 0.75, 0.0]))
    with pytest.raises(ValueError, match="weights"):
        propagate_uncertainty(lambda z: z[:, 0], x, weights=x.new_tensor([0, -1, 2]))


def test_gaussian_quadrature_mixed_marginals_and_efficiency():
    t = torch.tensor(0.0, dtype=torch.double)
    law = [Normal(t, t + 1), Uniform(t - 1, t + 1)]

    def response(z):
        return z[:, 0].square() + z[:, 1].square()

    rule = quadrature_rule(law, 3)
    torch.testing.assert_close(rule.weights.sum(), t + 1)
    result = quadrature_propagate(response, law, 3)
    torch.testing.assert_close(result.mean, t + 4 / 3, atol=1e-12, rtol=0)
    torch.testing.assert_close(result.variance, t + 2 + 4 / 45, atol=1e-12, rtol=0)
    assert len(result.values) == 9
    mc = propagate_uncertainty(response, law, 9, method="mc", seed=42)
    assert (result.mean - (t + 4 / 3)).abs() < (mc.mean - (t + 4 / 3)).abs()
    with pytest.raises(ValueError, match="max_nodes"):
        quadrature_rule(law, 100, max_nodes=100)


def test_correlated_gaussian_quadrature():
    loc = torch.tensor([1.0, 2.0], dtype=torch.double)
    cov = loc.new_tensor([[2.0, 0.7], [0.7, 1.0]])
    w = loc.new_tensor([2.0, -1.0])
    law = MultivariateNormal(loc, cov)
    result = quadrature_propagate(lambda z: z @ w, law, 2)
    torch.testing.assert_close(result.mean, loc.new_zeros(()), atol=1e-12, rtol=0)
    torch.testing.assert_close(result.variance, w @ cov @ w)


def test_polynomial_chaos_recovers_mixed_quadratic():
    t = torch.tensor(0.0, dtype=torch.double)
    law = [Normal(t, t + 1), Uniform(t - 1, t + 1)]

    def response(z):
        return 2 + z[:, 0].square() + 3 * z[:, 1] + z[:, 0] * z[:, 1]

    result = polynomial_chaos(response, law, degree=2)
    torch.testing.assert_close(result.mean, t + 3)
    torch.testing.assert_close(result.variance, t + 2 + 3 + 1 / 3)
    assert result.residual_mean_square < 1e-22
    x = t.new_tensor([[0.1, -0.5], [2.5, 0.7]])
    torch.testing.assert_close(result.predict(x), response(x))
    assert len(result.coefficients) == 6
    with pytest.raises(ValueError, match="max_terms"):
        polynomial_chaos(response, law, degree=2, max_terms=3)


@pytest.mark.parametrize("scaled", [False, True])
def test_analytic_rbf_gp_matches_quadrature(scaled):
    x = torch.linspace(-1, 1, 8, dtype=torch.double).unsqueeze(-1)
    kernel = RBFKernel(ard_num_dims=1)
    if scaled:
        kernel = ScaleKernel(kernel)
    model = SingleTaskGP(x, x.sin(), covar_module=kernel, outcome_transform=None).eval()
    law = Normal(x.new_tensor(0.2), x.new_tensor(0.25))
    analytic = analytic_gp_propagate(model, law)
    quadrature = quadrature_propagate(model, law, 32, include_model_uncertainty=True)
    torch.testing.assert_close(analytic.mean, quadrature.mean, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(
        analytic.input_variance, quadrature.input_variance, atol=1e-7, rtol=1e-6
    )
    torch.testing.assert_close(
        analytic.conditional_variance, quadrature.conditional_variance, atol=1e-7, rtol=1e-6
    )
    noisy = analytic_gp_propagate(model, law, observation_noise=True)
    torch.testing.assert_close(noisy.variance - analytic.variance, model.likelihood.noise.squeeze())
    mean_only = analytic_gp_propagate(model, law, include_model_uncertainty=False)
    torch.testing.assert_close(mean_only.variance, analytic.input_variance)


def test_analytic_correlated_gaussian_gp_and_transform_guard():
    x = torch.tensor(
        [[-1.0, -1.0], [-1.0, 1.0], [0.0, 0.0], [1.0, -1.0], [1.0, 1.0]], dtype=torch.double
    )
    y = (x[:, :1] + x[:, 1:].square()).sin()
    law = MultivariateNormal(x.new_zeros(2), x.new_tensor([[0.06, 0.02], [0.02, 0.09]]))
    model = SingleTaskGP(
        x, y, covar_module=RBFKernel(ard_num_dims=2), outcome_transform=None
    ).eval()
    exact = analytic_gp_propagate(model, law)
    quad = quadrature_propagate(model, law, 16, include_model_uncertainty=True)
    torch.testing.assert_close(exact.mean, quad.mean, atol=1e-6, rtol=0)
    torch.testing.assert_close(exact.variance, quad.variance, atol=1e-6, rtol=0)
    transformed = SingleTaskGP(x, y).eval()
    with pytest.raises(ValueError, match="transforms"):
        analytic_gp_propagate(transformed, law)
