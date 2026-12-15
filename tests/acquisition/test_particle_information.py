import math

import torch
from torch.distributions import MultivariateNormal

from robotorchan.acquisition.active_learning.particle_information import (
    gaussian_mixture_information_gain,
)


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
