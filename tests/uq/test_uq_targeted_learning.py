import torch
from botorch.models import SingleTaskGP

from robotorchan.uq.active_learning import (
    FunctionalVarianceReduction,
    smooth_risk_coefficients,
    sobol_first_order_coefficients,
)


def test_functional_variance_reduction():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(x, x.sin()).eval()
    points = x[::2]
    weights = x.new_full((len(points),), 1 / len(points))
    acquisition = FunctionalVarianceReduction(model, points, weights)
    candidates = torch.linspace(0, 1, 11, dtype=x.dtype).reshape(-1, 1, 1)
    candidates.requires_grad_(True)
    scores = acquisition(candidates)
    expected = []
    for candidate in candidates:
        joint = model.posterior(torch.cat((points, candidate)))
        cov = joint.distribution.covariance_matrix
        noisy = model.posterior(candidate, observation_noise=True).variance.squeeze()
        expected.append((weights @ cov[:-1, -1]).square() / noisy)
    torch.testing.assert_close(scores, torch.stack(expected))
    assert torch.isfinite(torch.autograd.grad(scores.sum(), candidates)[0]).all()
    assert scores.max() >= scores.mean()
    assert scores.max() >= scores[model.posterior(candidates).variance.flatten().argmax()]


def test_risk_linearization():
    mean = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.double, requires_grad=True)
    target = torch.special.ndtr(mean / 0.2).mean()
    expected = torch.autograd.grad(target, mean)[0]
    torch.testing.assert_close(smooth_risk_coefficients(mean, 0.0, 0.2), expected)


def test_sobol_linearization():
    a = torch.tensor([0.0, 1.0, 2.0], dtype=torch.double)
    b = a.flip(0)
    mixed = b.clone()
    coefficients = sobol_first_order_coefficients(a, b, mixed)
    assert coefficients.shape == (9,)
    torch.testing.assert_close(coefficients.sum(), a.new_zeros(()))
    torch.testing.assert_close(coefficients @ torch.cat((a, b, mixed)), a.new_zeros(()))
