import pytest
import torch
from gpytorch.priors import GammaPrior
from torch.distributions import MultivariateNormal

from robotorchan.physics.calibration import (
    GaussianCalibration,
    calibration_identifiability,
    calibration_laplace,
    calibration_posterior_sensitivity,
    calibration_predictive_moments,
    calibration_prior_sensitivity,
    calibration_split_rhat,
    fit_calibration_map,
    fit_calibration_variational,
    gaussian_calibration_log_likelihood,
    sample_calibration_mcmc,
    sample_calibration_prediction,
)
from robotorchan.physics.parameters import PhysicalParameter


def test_linear_gaussian_calibration():
    x = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=torch.double)
    y = torch.tensor([1.0, 2.0, 4.0], dtype=x.dtype)
    covariance = 0.2 * torch.eye(3, dtype=x.dtype) + 0.1 * torch.ones(3, 3, dtype=x.dtype)
    identity = torch.eye(2, dtype=x.dtype)

    def log_density(theta):
        likelihood = gaussian_calibration_log_likelihood(y, x @ theta, covariance)
        return likelihood - theta.square().sum() / 2

    precision = identity + x.mT @ torch.linalg.solve(covariance, x)
    expected = torch.linalg.solve(precision, x.mT @ torch.linalg.solve(covariance, y))
    result = fit_calibration_map(log_density, torch.zeros(2, dtype=x.dtype))
    torch.testing.assert_close(result.mode, expected, atol=1e-5, rtol=1e-5)
    assert result.gradient_norm < 1e-4
    posterior = calibration_laplace(log_density, result.mode)
    torch.testing.assert_close(posterior.covariance_matrix, torch.linalg.inv(precision))


def test_flat_direction_rejected():
    with pytest.raises(ValueError, match="positive definite"):
        calibration_laplace(lambda t: -t[0].square(), torch.zeros(2, dtype=torch.double))


def test_likelihood_matches_distribution():
    y = torch.tensor([1.0, 2.0], dtype=torch.double)
    mean = torch.zeros_like(y)
    cov = torch.eye(2, dtype=y.dtype)
    torch.testing.assert_close(
        gaussian_calibration_log_likelihood(y, mean, cov),
        MultivariateNormal(mean, cov).log_prob(y),
    )


def test_metropolis_gaussian_moments():
    mean = torch.tensor([1.0, -0.5], dtype=torch.double)
    scale = torch.tensor([0.7, 1.2], dtype=mean.dtype)

    def log_density(theta):
        return -0.5 * ((theta - mean) / scale).square().sum()

    result = sample_calibration_mcmc(
        log_density,
        torch.zeros(4, 2, dtype=mean.dtype),
        num_samples=3000,
        warmup=500,
        proposal_scale=1.0,
        generator=torch.Generator().manual_seed(42),
    )
    assert result.samples.shape == (4, 3000, 2)
    assert ((result.acceptance_rate > 0.1) & (result.acceptance_rate < 0.9)).all()
    draws = result.samples.flatten(0, 1)
    torch.testing.assert_close(draws.mean(0), mean, atol=0.12, rtol=0)
    torch.testing.assert_close(draws.std(0), scale, atol=0.12, rtol=0)


def test_metropolis_rejects_outside_support():
    initial = torch.tensor([0.5], dtype=torch.double)

    def log_density(theta):
        return theta.new_tensor(0.0 if 0 < theta[0] < 1 else -float("inf"))

    result = sample_calibration_mcmc(
        log_density, initial, num_samples=100, warmup=0, proposal_scale=2.0
    )
    assert ((result.samples > 0) & (result.samples < 1)).all()


def test_variational_gaussian_moments():
    mean = torch.tensor([1.0, -0.5], dtype=torch.double)
    scale = torch.tensor([0.7, 1.2], dtype=mean.dtype)

    def log_density(theta):
        return -0.5 * ((theta - mean) / scale).square().sum()

    result = fit_calibration_variational(
        log_density,
        torch.zeros_like(mean),
        num_steps=500,
        mc_samples=64,
        generator=torch.Generator().manual_seed(23),
    )
    torch.testing.assert_close(result.posterior.mean, mean, atol=0.15, rtol=0)
    torch.testing.assert_close(result.posterior.stddev, scale, atol=0.15, rtol=0)
    assert result.elbo_history.shape == (500,)
    assert torch.isfinite(result.elbo_history).all()


def test_joint_calibration_and_conditional_prediction():
    x = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    y = torch.tensor([2.0, 3.0], dtype=x.dtype)
    theta = torch.tensor([1.0, 0.0], dtype=x.dtype, requires_grad=True)

    def physical_model(inputs, params):
        return params[0] * inputs[:, 0]

    def kernel(left, right, params):
        distance = (left - right.mT).square()
        return params[1].exp() * (-distance / 2).exp()

    calibration = GaussianCalibration(
        x, y, physical_model, kernel, 0.2, lambda t: -t.square().sum() / 2
    )
    cov = kernel(x, x, theta)
    total = cov + 0.2 * torch.eye(2, dtype=x.dtype)
    mean = physical_model(x, theta)
    expected = MultivariateNormal(mean, total).log_prob(y) - theta.square().sum() / 2
    torch.testing.assert_close(calibration(theta), expected)
    gradient = torch.autograd.grad(calibration(theta), theta)[0]
    assert torch.isfinite(gradient).all()
    assert (gradient.abs() > 1e-6).all()
    prediction = calibration.conditional_prediction(x, theta)
    torch.testing.assert_close(prediction.mean, mean + cov @ torch.linalg.solve(total, y - mean))
    expected_covariance = cov - cov @ torch.linalg.solve(total, cov)
    torch.testing.assert_close(prediction.covariance_matrix, expected_covariance)


def test_identifiability_detects_confounded_parameters():
    theta = torch.ones(2, dtype=torch.double)
    x = torch.arange(1, 4, dtype=theta.dtype)
    result = calibration_identifiability(lambda t: x * t.sum(), theta)
    assert result.rank == 1
    assert torch.isinf(result.condition_number)
    torch.testing.assert_close(
        result.right_singular_vectors[-1].sum(), theta.new_tensor(0.0), atol=1e-8, rtol=0
    )


def test_identifiability_whitened_full_rank():
    theta = torch.ones(2, dtype=torch.double)
    covariance = torch.diag(theta.new_tensor([4.0, 1.0]))
    result = calibration_identifiability(lambda t: t, theta, covariance=covariance)
    assert result.rank == 2
    torch.testing.assert_close(result.singular_values, theta.new_tensor([1.0, 0.5]))
    torch.testing.assert_close(result.condition_number, theta.new_tensor(2.0))


def test_predictive_total_covariance():
    samples = torch.tensor([[[-1.0], [1.0]]], dtype=torch.double)
    covariance = torch.eye(2, dtype=samples.dtype) * 0.5

    def predict(theta):
        return MultivariateNormal(theta.expand(2), covariance)

    result = calibration_predictive_moments(predict, samples)
    torch.testing.assert_close(result.mean, torch.zeros(2, dtype=samples.dtype))
    torch.testing.assert_close(result.conditional_covariance, covariance)
    torch.testing.assert_close(result.parameter_covariance, torch.ones_like(covariance))
    torch.testing.assert_close(result.covariance_matrix, covariance + 1)


def test_prior_sensitivity_analytic_modes():
    initial = torch.zeros(1, dtype=torch.double)

    def likelihood(theta):
        return -0.5 * (theta - 2).square().sum()

    results = calibration_prior_sensitivity(
        likelihood,
        [lambda t: -0.5 * t.square().sum(), lambda t: -1.5 * t.square().sum()],
        initial,
    )
    torch.testing.assert_close(results[0].mode, initial + 1)
    torch.testing.assert_close(results[1].mode, initial + 0.5)


def test_physical_parameter_raw_prior_jacobian():
    parameter = PhysicalParameter(
        torch.tensor(1.0, dtype=torch.double),
        trainable=True,
        lower=0.0,
        prior=GammaPrior(2.0, 1.0),
    ).double()
    raw = torch.tensor(0.3, dtype=torch.double, requires_grad=True)
    original = parameter.value.detach().clone()
    value = parameter.value_from_raw(raw)
    expected = parameter.physical_prior.log_prob(value) + torch.nn.functional.logsigmoid(raw)
    actual = parameter.raw_log_prior(raw)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, raw)[0], torch.autograd.grad(expected, raw)[0]
    )
    with torch.no_grad():
        torch.testing.assert_close(parameter.raw_log_prior(raw.detach()), expected.detach())
    torch.testing.assert_close(parameter.value, original)


def test_split_rhat_separated_and_constant_chains():
    generator = torch.Generator().manual_seed(44)
    draws = torch.randn(4, 1000, 2, dtype=torch.double, generator=generator)
    assert (calibration_split_rhat(draws) < 1.02).all()
    draws[0, :, 0] += 5
    assert calibration_split_rhat(draws)[0] > 1.1
    assert torch.isinf(calibration_split_rhat(torch.ones_like(draws))).all()


def test_posterior_sensitivity_uses_alternative_priors():
    initial = torch.zeros(1, dtype=torch.double)

    def likelihood(theta):
        return -0.5 * (theta - 2).square().sum()

    def infer(density):
        mode = fit_calibration_map(density, initial).mode
        posterior = calibration_laplace(density, mode)
        return torch.stack((posterior.mean, posterior.stddev))

    results = calibration_posterior_sensitivity(
        likelihood,
        [lambda t: -0.5 * t.square().sum(), lambda t: -1.5 * t.square().sum()],
        infer,
    )
    torch.testing.assert_close(results[0][:, 0], initial.new_tensor([1.0, 2**-0.5]))
    torch.testing.assert_close(results[1][:, 0], initial.new_tensor([0.5, 0.5]))


def test_predictive_mixture_sampling_preserves_joint_parameter_draw():
    samples = torch.tensor([[-3.0], [3.0]], dtype=torch.double)
    covariance = torch.eye(2, dtype=samples.dtype) * 0.01
    factor = torch.linalg.cholesky(covariance)

    def predict(theta):
        return MultivariateNormal(theta.expand(2), scale_tril=factor)

    draws = sample_calibration_prediction(
        predict, samples, num_samples=300, generator=torch.Generator().manual_seed(7)
    )
    assert draws.shape == (300, 2)
    assert (draws[:, 0] * draws[:, 1] > 0).all()
    assert (draws.abs() > 2).all()
    assert (draws[:, 0] > 0).any()
    assert (draws[:, 0] < 0).any()


def test_calibration_prediction_explicit_jitter():
    x = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    theta = x.new_ones(1)

    def mean(inputs, params):
        return inputs[:, 0] * params[0]

    def kernel(left, right, params):
        return params[0] * (-(left - right.mT).square()).exp()

    problem = GaussianCalibration(x, x[:, 0], mean, kernel, 0.01, lambda t: -t.square().sum())
    query = x[:1].expand(3, 1)
    result = problem.conditional_prediction(query, theta, jitter=1e-10)
    assert torch.linalg.eigvalsh(result.covariance_matrix).min() > 0
    single = problem.conditional_prediction(x[:1], theta)
    expected = single.covariance_matrix.expand(3, 3) + 1e-10 * torch.eye(3, dtype=x.dtype)
    torch.testing.assert_close(result.covariance_matrix, expected)
    with pytest.raises(ValueError, match="jitter"):
        problem.conditional_prediction(query, theta, jitter=-1.0)
