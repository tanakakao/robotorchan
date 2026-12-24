import math

import pytest
import torch
from torch.distributions import MultivariateNormal

from robotorchan.acquisition import create_acquisition
from robotorchan.acquisition.active_learning.particle_information import (
    _scalar_gaussian_log_density,
    gaussian_mixture_information_gain,
    make_particle_calibration_information_gain,
    qParticleInformationGain,
    update_gaussian_hypothesis_log_weights,
)
from robotorchan.configuration import build_component
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.physics.calibration import GaussianCalibration


def test_identical_and_separated_hypotheses():
    means = torch.tensor([[[0.0], [0.0]], [[-10.0], [10.0]]], dtype=torch.double)
    covariance = means.new_ones(2, 2, 1, 1)
    samples = torch.randn(128, 1, dtype=means.dtype, generator=torch.Generator().manual_seed(7))
    weights = means.new_tensor([0.25, 0.75])
    score = gaussian_mixture_information_gain(means, covariance, samples, weights=weights)
    entropy = -(weights * weights.log()).sum()
    torch.testing.assert_close(score, torch.stack((entropy * 0, entropy)))
    single = gaussian_mixture_information_gain(
        means, covariance, samples, weights=means.new_tensor([0.0, 1.0])
    )
    torch.testing.assert_close(single, torch.zeros_like(single))


def test_joint_mixture_information_matches_explicit_density_and_gradient():
    means = torch.tensor([[0.0, 0.5], [0.3, 1.0]], dtype=torch.double, requires_grad=True)
    covariance = means.new_tensor([[[0.4, 0.1], [0.1, 0.3]], [[0.5, 0.2], [0.2, 0.6]]])
    samples = means.new_tensor([[0.0, 0.0], [1.0, -0.5], [-1.0, 0.5]])
    actual = gaussian_mixture_information_gain(means, covariance, samples)
    distributions = [MultivariateNormal(m, c) for m, c in zip(means, covariance, strict=True)]
    terms = []
    for dist in distributions:
        y = dist.mean + samples @ dist.scale_tril.mT
        log_mixture = torch.stack([component.log_prob(y) for component in distributions])
        log_mixture = torch.logsumexp(log_mixture, dim=0) - math.log(2)
        terms.append((dist.log_prob(y) - log_mixture).mean())
    torch.testing.assert_close(actual, torch.stack(terms).mean())
    assert torch.isfinite(torch.autograd.grad(actual, means)[0]).all()


def test_particle_acquisition_discriminates_models_and_handles_pending():
    samples = torch.randn(64, 3, dtype=torch.double, generator=torch.Generator().manual_seed(8))

    def prediction(x):
        signal = x[..., 0]
        means = torch.stack((signal, -signal), dim=-2)
        covariance = 0.1 * torch.eye(x.shape[-2], dtype=x.dtype, device=x.device)
        return means, covariance.expand(*means.shape, means.shape[-1])

    acq = qParticleInformationGain(prediction, samples)
    query = samples.new_tensor([[[0.0]], [[0.8]]]).requires_grad_()
    configured = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "qParticleInformationGain",
            "params": {
                "prediction": {"$ref": "prediction"},
                "base_samples": samples.tolist(),
            },
        },
        references={"prediction": prediction},
    )
    assert type(configured) is type(acq)
    torch.testing.assert_close(configured(query), acq(query))
    scores = acq(query)
    assert scores.shape == (2,)
    assert scores[1] > scores[0]
    assert torch.isfinite(torch.autograd.grad(scores.sum(), query)[0]).all()
    torch.testing.assert_close(acq(query), scores)
    pending = samples.new_tensor([[0.4]])
    acq.set_X_pending(pending)
    joint = torch.cat((query, pending.expand(2, -1, -1)), dim=-2)
    means, covariances = prediction(joint)
    torch.testing.assert_close(
        acq(query), gaussian_mixture_information_gain(means, covariances, samples[:, :2])
    )
    acq.set_X_pending(None)
    candidate, value = optimize_acqf(
        acq,
        samples.new_tensor([[0.0], [1.0]]),
        q=1,
        optimizer="sobol",
        raw_samples=32,
        seed=7,
    )
    assert candidate.shape == (1, 1)
    assert candidate.item() > 0.5
    assert torch.isfinite(value).all()


def test_particle_calibration_uses_joint_nonlinear_conditional_predictions():
    train = torch.tensor([[0.0], [0.5]], dtype=torch.double)

    def physical(x, theta):
        return torch.sin(theta[0] * x[:, 0])

    def kernel(left, right, theta):
        return theta[1].exp() * (-(left - right.mT).square()).exp()

    problem = GaussianCalibration(
        train, train[:, 0], physical, kernel, 0.1, lambda t: -t.square().sum()
    )
    draws = train.new_tensor([[[1.0, -2.0], [3.0, -1.0]], [[2.0, -3.0], [4.0, -1.5]]])
    base = torch.randn(32, 2, dtype=train.dtype, generator=torch.Generator().manual_seed(9))
    weights = train.new_tensor([0.1, 0.2, 0.3, 0.4])
    acq = make_particle_calibration_information_gain(problem, draws, 0.1, base, weights=weights)
    query = train.new_tensor([[[0.2], [0.8]], [[0.4], [0.9]]]).requires_grad_()
    expected = []
    for points in query:
        predictions = [
            problem.conditional_prediction(points, theta, jitter=1e-8)
            for theta in draws.flatten(0, 1)
        ]
        means = torch.stack([p.mean for p in predictions])
        covariances = torch.stack([p.covariance_matrix for p in predictions])
        covariances = covariances + 0.1 * torch.eye(2, dtype=train.dtype)
        information = gaussian_mixture_information_gain(means, covariances, base, weights=weights)
        expected.append(information)
    torch.testing.assert_close(acq(query), torch.stack(expected))
    assert torch.isfinite(torch.autograd.grad(acq(query).sum(), query)[0]).all()
    pending = train.new_tensor([[0.3]])
    points = query[:, :1]
    joint = torch.cat((points, pending.expand(len(points), -1, -1)), dim=-2)
    pending_acq = create_acquisition(
        "ParticleCalibrationInformationGain",
        problem,
        draws,
        0.1,
        base,
        weights=weights,
        X_pending=pending,
    )
    torch.testing.assert_close(pending_acq(points), acq(joint))

    probabilities = train.new_tensor([0.3, 0.7])
    grouped = create_acquisition(
        "ModelDiscriminationInformationGain",
        [problem, problem],
        [draws[0], draws[1]],
        probabilities,
        0.1,
        base,
        X_pending=pending,
    )
    means, covariances = acq.prediction(joint)
    expected = gaussian_mixture_information_gain(
        means,
        covariances,
        base,
        weights=probabilities.repeat_interleave(2) / 2,
        groups=torch.tensor([0, 0, 1, 1]),
    )
    torch.testing.assert_close(grouped(points), expected)
    configured = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "ParticleCalibrationInformationGain",
            "params": {
                "calibration": {"$ref": "problem"},
                "parameter_samples": draws.tolist(),
                "observation_variance": 0.1,
                "base_samples": {"$ref": "base"},
                "weights": weights.tolist(),
                "X_pending": pending.tolist(),
            },
        },
        references={"problem": problem, "base": base},
    )
    torch.testing.assert_close(configured(points), pending_acq(points))
    configured_grouped = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "ModelDiscriminationInformationGain",
            "params": {
                "calibrations": [{"$ref": "problem"}, {"$ref": "problem"}],
                "parameter_samples": [draws[0].tolist(), {"$ref": "draws"}],
                "model_probabilities": probabilities.tolist(),
                "observation_variance": 0.1,
                "base_samples": base.tolist(),
                "X_pending": pending.tolist(),
            },
        },
        references={"problem": problem, "draws": draws[1]},
    )
    torch.testing.assert_close(configured_grouped(points), grouped(points))


def test_hypothesis_weight_update_matches_joint_bayes_rule():
    means = torch.tensor([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]], dtype=torch.double)
    covariances = means.new_tensor(
        [[[1.0, 0.4], [0.4, 1.0]], [[1.0, 0.4], [0.4, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]
    )
    prior = means.new_tensor([0.4, 0.6, 0.0])
    observed = means.new_tensor([1.1, 0.9])
    actual = update_gaussian_hypothesis_log_weights(prior.log(), observed, means, covariances)
    likelihood = MultivariateNormal(means, covariances).log_prob(observed)
    expected = torch.log_softmax(prior.log() + likelihood, dim=0)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.exp().sum(), means.new_tensor(1.0))
    assert actual[1].exp() > prior[1]
    assert torch.isneginf(actual[2])


def test_hypothesis_sequential_conditional_update_matches_joint_update():
    means = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    covariance = means.new_tensor([[1.0, 0.4], [0.4, 1.0]])
    covariances = covariance.expand(2, 2, 2)
    observed = means.new_tensor([0.8, 1.2])
    prior = means.new_tensor([0.5, 0.5]).log()
    joint = update_gaussian_hypothesis_log_weights(prior, observed, means, covariances)
    first = update_gaussian_hypothesis_log_weights(
        prior, observed[:1], means[:, :1], covariances[:, :1, :1]
    )
    conditional_mean = means[:, 1:] + 0.4 * (observed[0] - means[:, :1])
    conditional_covariance = means.new_full((2, 1, 1), 1.0 - 0.4**2)
    sequential = update_gaussian_hypothesis_log_weights(
        first, observed[1:], conditional_mean, conditional_covariance
    )
    torch.testing.assert_close(sequential, joint)


def test_group_information_marginalizes_internal_parameter_uncertainty():
    means = torch.tensor([[-8.0], [8.0], [-8.0], [8.0]], dtype=torch.double)
    covariances = means.new_ones(4, 1, 1)
    base = torch.randn(64, 1, dtype=means.dtype, generator=torch.Generator().manual_seed(11))
    weights = means.new_tensor([0.1, 0.1, 0.4, 0.4])
    groups = torch.tensor([2, 2, 9, 9])
    particle_information = gaussian_mixture_information_gain(
        means, covariances, base, weights=weights
    )
    group_information = gaussian_mixture_information_gain(
        means, covariances, base, weights=weights, groups=groups
    )
    assert particle_information > 0.6
    torch.testing.assert_close(group_information, means.new_tensor(0.0), atol=1e-12, rtol=0)
    singleton = gaussian_mixture_information_gain(
        means, covariances, base, weights=weights, groups=torch.arange(4)
    )
    torch.testing.assert_close(singleton, particle_information)
    one_group = gaussian_mixture_information_gain(
        means, covariances, base, groups=torch.zeros(4, dtype=torch.long)
    )
    torch.testing.assert_close(one_group, means.new_tensor(0.0), atol=1e-12, rtol=0)


def test_group_information_matches_explicit_conditional_mixture():
    means = torch.tensor([[0.0, 0.5], [0.3, 1.0], [-0.5, 0.1]], dtype=torch.double)
    means.requires_grad_()
    covariance = means.new_tensor([[0.4, 0.1], [0.1, 0.3]]).expand(3, 2, 2)
    base = means.new_tensor([[0.0, 0.0], [1.0, -0.5], [-1.0, 0.5]])
    weights = means.new_tensor([0.2, 0.3, 0.5])
    groups = torch.tensor([4, 4, 7])
    actual = gaussian_mixture_information_gain(
        means, covariance, base, weights=weights, groups=groups
    )
    distributions = [MultivariateNormal(m, c) for m, c in zip(means, covariance, strict=True)]
    terms = []
    for index, dist in enumerate(distributions):
        y = dist.mean + base @ dist.scale_tril.mT
        log_density = torch.stack([component.log_prob(y) for component in distributions], dim=-1)
        joint = log_density + weights.log()
        mask = groups == groups[index]
        conditional = torch.logsumexp(joint[:, mask], dim=-1) - weights[mask].sum().log()
        terms.append(weights[index] * (conditional - torch.logsumexp(joint, dim=-1)).mean())
    torch.testing.assert_close(actual, torch.stack(terms).sum())
    assert torch.isfinite(torch.autograd.grad(actual, means)[0]).all()
    with pytest.raises(ValueError, match="groups"):
        gaussian_mixture_information_gain(means, covariance, base, groups=groups.float())


def test_grouped_acquisition_selects_structure_not_internal_parameters():
    base = torch.randn(128, 1, dtype=torch.double, generator=torch.Generator().manual_seed(12))

    def prediction(x):
        z = x[..., 0]
        internal = 8 * (1 - z)
        structure = 3 * z
        means = torch.stack(
            (
                internal + structure,
                -internal + structure,
                internal - structure,
                -internal - structure,
            ),
            dim=-2,
        )
        covariances = 0.1 * torch.eye(x.shape[-2], dtype=x.dtype, device=x.device)
        return means, covariances.expand(*means.shape, means.shape[-1])

    acq = qParticleInformationGain(prediction, base, groups=torch.tensor([0, 0, 1, 1]))
    endpoints = base.new_tensor([[[0.0]], [[1.0]]])
    scores = acq(endpoints)
    torch.testing.assert_close(scores[0], base.new_tensor(0.0), atol=1e-12, rtol=0)
    assert scores[1] > 0.6
    candidate, value = optimize_acqf(
        acq,
        base.new_tensor([[0.0], [1.0]]),
        q=1,
        optimizer="sobol",
        raw_samples=32,
        seed=12,
    )
    assert candidate.item() > 0.1
    assert value > scores[0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hypothesis_update_ignores_large_common_log_prior_offset(dtype):
    means = torch.tensor([[0.0], [2.0], [5.0]], dtype=dtype)
    covariances = means.new_ones(3, 1, 1)
    observed = means.new_tensor([1.7])
    prior = means.new_tensor([0.0, 0.0, -torch.inf])
    offset = 1e20
    expected = update_gaussian_hypothesis_log_weights(prior, observed, means, covariances)
    for shift in (offset, -offset):
        actual = update_gaussian_hypothesis_log_weights(prior + shift, observed, means, covariances)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.exp().sum(), means.new_tensor(1.0))
        assert torch.isneginf(actual[2])


def test_particle_zero_weight_has_finite_active_weight_gradients():
    means = torch.tensor([[-2.0], [2.0], [0.0]], dtype=torch.double)
    covariance = means.new_ones(3, 1, 1)
    samples = means.new_tensor([[-1.0], [0.0], [1.0]])
    weights = means.new_tensor([0.3, 0.7, 0.0]).requires_grad_()
    value = gaussian_mixture_information_gain(means, covariance, samples, weights=weights)
    gradient = torch.autograd.grad(value, weights)[0]
    assert torch.isfinite(gradient).all()
    # Zero-mass components are excluded by contract, not optimized across zero.
    assert gradient[-1] == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch_shape", [(), (2, 3)])
def test_scalar_gaussian_density_matches_multivariate_values_and_gradients(dtype, batch_shape):
    generator = torch.Generator().manual_seed(17)
    means = torch.randn(*batch_shape, 4, 1, dtype=dtype, generator=generator)
    means.requires_grad_()
    factor = torch.rand(*batch_shape, 4, 1, 1, dtype=dtype, generator=generator) + 0.3
    factor.requires_grad_()
    base = torch.randn(8, 1, dtype=dtype, generator=generator)
    draws = means.unsqueeze(-2) + base @ factor.mT
    actual = _scalar_gaussian_log_density(means, factor, draws)
    distribution = MultivariateNormal(
        means.unsqueeze(-3).unsqueeze(-3),
        scale_tril=factor.unsqueeze(-4).unsqueeze(-4),
    )
    expected = distribution.log_prob(draws.unsqueeze(-2))
    assert actual.shape == (*batch_shape, 4, 8, 4)
    torch.testing.assert_close(actual, expected)
    weights = torch.randn(actual.shape, dtype=dtype, generator=generator)
    actual_grads = torch.autograd.grad((actual * weights).sum(), (means, factor), retain_graph=True)
    expected_grads = torch.autograd.grad((expected * weights).sum(), (means, factor))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-4, rtol=2e-5)
