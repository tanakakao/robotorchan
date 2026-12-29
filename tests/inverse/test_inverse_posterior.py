from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from torch.distributions import (
    Independent,
    LogNormal,
    MultivariateNormal,
    Normal,
    StudentT,
    Uniform,
    transforms,
)

from robotorchan.inverse import InversePosterior, InverseProblem
from robotorchan.physics import calibration_laplace, fit_calibration_map


@pytest.fixture
def target():
    y = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.double)
    problem = InverseProblem(
        parameter_dim=1,
        observed=y,
        mask=y.isfinite(),
        forward=lambda t: t * y.new_tensor([1.0, -1.0, 2.0]),
    )
    return InversePosterior(
        problem=problem,
        prior=Independent(Normal(y.new_zeros(1), y.new_ones(1)), 1),
        noise=y.new_tensor([[1.0, 0.2, 0.5], [0.2, 2.0, 0.1], [0.5, 0.1, 1.0]]),
    )


def test_masked_normalization_and_calibration(target):
    t = target.noise.new_tensor([0.0])
    points = t.new_tensor([[[-1.0], [0.0]], [[1.0], [2.0]]])
    # Factor the retained Gaussian into a marginal and a conditional.
    z = points[..., 0]
    expected = Normal(z, 1.0).log_prob(t[0] + 1.0) + Normal(
        2 * z + 0.5 * (1 - z), 0.75**0.5
    ).log_prob(t[0] + 3.0)
    torch.testing.assert_close(target.log_likelihood(points), expected)
    torch.testing.assert_close(target.log_likelihood(t), expected[0, 1])
    result = fit_calibration_map(target, t)
    posterior = calibration_laplace(target, result.mode)
    torch.testing.assert_close(result.mode, t + 1.2, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(posterior.variance, t + 0.2, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("family", ["normal", "student"])
def test_integrated_likelihood(family):
    grid = torch.linspace(-100.0, 100.0, 20001, dtype=torch.double)
    zero = grid.new_zeros(1)
    prior = Independent(Normal(zero, 1.0), 1)
    noise = prior if family == "normal" else Independent(StudentT(5.0, zero, 1.0), 1)
    target = InversePosterior(
        problem=InverseProblem(parameter_dim=1, observed=zero, forward=lambda t: t),
        prior=prior,
        noise=noise,
    )
    # Unit-slope location family, so integration over theta equals integration over y.
    mass = torch.trapezoid(target.log_likelihood(grid[:, None]).exp(), grid)
    torch.testing.assert_close(mass, grid.new_tensor(1.0), atol=1e-8, rtol=0.0)


@pytest.mark.parametrize("vector", [False, True])
def test_raw_log_density_and_gradient(vector):
    raw = torch.tensor([-0.4, 0.7], dtype=torch.double, requires_grad=True)
    zero = torch.zeros_like(raw)
    prior = Independent(LogNormal(zero, 1.0), 1)
    transform = transforms.ExpTransform()
    if vector:
        transform = transforms.IndependentTransform(transform, 1)
    target = InversePosterior(
        problem=InverseProblem(parameter_dim=2, observed=zero, forward=lambda x: x),
        prior=prior,
        noise=torch.eye(2, dtype=raw.dtype),
        transform=transform,
    )
    actual = target(raw)
    standard = Independent(Normal(zero, 1.0), 1)
    expected = standard.log_prob(raw) + standard.log_prob(raw.exp())
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, raw)[0], -raw - raw.exp().square())


def test_support_and_bounds_precede_forward(target):
    forward = Mock(side_effect=AssertionError("simulator called"))
    y = target.problem.observed
    p = replace(target.problem, forward=forward, bounds=y.new_tensor([[-1.0], [1.0]]))
    bounded = replace(
        target, problem=p, prior=Independent(Uniform(y.new_zeros(1), y.new_full((1,), 2.0)), 1)
    )
    for x in (-0.5, 1.5):
        assert torch.isneginf(bounded(y.new_tensor([x])))
    forward.assert_not_called()


def test_joint_prior_and_measurement_distribution(target):
    y = target.noise.new_tensor([1.0, 2.0])
    covariance = target.noise[:2, :2]
    prior = MultivariateNormal(y, covariance)
    noise = MultivariateNormal(y / 2, covariance)
    p = InverseProblem(parameter_dim=2, observed=y, forward=lambda x: x)
    joint = InversePosterior(problem=p, prior=prior, noise=noise)
    torch.testing.assert_close(joint(y), prior.log_prob(y) + noise.log_prob(y - y))


@pytest.mark.parametrize("kind", ["shape", "asymmetric", "indefinite", "nan", "dtype", "device"])
def test_invalid_covariance(target, kind):
    r = target.noise.clone()
    if kind == "shape":
        r = r[:2, :2]
    elif kind == "asymmetric":
        r[0, 1] = 1.0
    elif kind == "indefinite":
        r[1, 1] = -1.0
    elif kind == "nan":
        r[1, 1] = float("nan")
    elif kind == "dtype":
        r = r.float()
    else:
        r = r.to("meta")
    with pytest.raises(ValueError, match="ovariance"):
        replace(target, noise=r)


def test_invalid_events_and_transform(target):
    with pytest.raises(ValueError, match="prior"):
        replace(target, prior=Normal(target.noise[0], 1.0))
    with pytest.raises(ValueError, match="noise"):
        replace(target, noise=target.prior)
    with pytest.raises(ValueError, match="bijective"):
        replace(target, transform=transforms.AbsTransform())
    with pytest.raises(ValueError, match="vector"):
        target(target.noise[:1, :1])
    with pytest.raises(ValueError, match="finite"):
        replace(target, transform=transforms.ExpTransform())(target.noise.new_tensor([1000.0]))


def test_bounded_errors_score_only_supported_residuals(target):
    y = target.problem.observed
    noise = Independent(Uniform(y.new_full((2,), -2.0), y.new_full((2,), 2.0)), 1)
    bounded = replace(target, noise=noise)
    points = y.new_tensor([[1.0], [0.0]])
    scores = bounded.log_likelihood(points)
    torch.testing.assert_close(scores[0], -y.new_tensor(16.0).log())
    assert torch.isneginf(scores[1])
    assert torch.isneginf(bounded(points[1]))
