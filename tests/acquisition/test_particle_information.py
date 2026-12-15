import math

import torch
from torch.distributions import MultivariateNormal

from robotorchan.acquisition.active_learning.particle_information import (
    gaussian_mixture_information_gain,
    make_particle_calibration_information_gain,
    qParticleInformationGain,
)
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
