"""Likelihood-free inference against known stochastic observation laws."""

from dataclasses import replace

import pytest
import torch
from scipy.stats import norm, truncnorm
from torch.distributions import Independent, MultivariateNormal, Normal, Uniform

from robotorchan.inverse import (
    InverseProblem,
    gaussian_synthetic_log_likelihood,
    sample_rejection_abc,
)


@pytest.fixture
def location():
    y = torch.tensor([0.0, 2.0], dtype=torch.double)

    def simulate(theta):
        return theta + torch.randn(len(theta), 2, dtype=theta.dtype)

    return InverseProblem(parameter_dim=1, observed=y, forward=simulate)


def _prior(y):
    return Independent(Normal(y.new_zeros(1), 1.0), 1)


def _average(x):
    return x.mean(-1, keepdim=True)


def test_abc_against_exact_tolerance_event(location):
    # The prior predictive mean is N(0,1.5). Given that mean z the
    # parameter is N(2z/3,1/3), also within the acceptance interval.
    y = location.observed
    a, b = 0.5 / 1.5**0.5, 1.5 / 1.5**0.5
    mean, variance = truncnorm.stats(a, b, scale=1.5**0.5, moments="mv")
    expected = y.new_tensor([norm.cdf(b) - norm.cdf(a), 2 * mean / 3, 1 / 3 + 4 * variance / 9])
    stats = []
    for seed in range(12):
        result = sample_rejection_abc(
            location, _prior(y), num_proposals=8192, seed=seed, tolerance=0.5, summary=_average
        )
        assert result.num_proposals == result.evaluations == 8192
        assert result.samples.shape == (len(result.distances), 1)
        assert (result.distances <= result.tolerance).all()
        stats.append([result.acceptance_rate, result.samples.mean(), result.samples.var()])
    estimates = y.new_tensor(stats)
    assert ((estimates.mean(0) - expected).abs() < 6 * estimates.std(0) / len(stats) ** 0.5).all()


def test_abc_mask_operator_bounds_and_inclusive_distance(location):
    y = location.observed.new_tensor([1.0, float("nan"), 0.0])
    calls = []

    def simulate(theta):
        assert (theta.abs() <= 0.5).all()
        calls.append(theta)
        return theta.expand(-1, 3)

    def distance(x, observed):
        torch.testing.assert_close(observed, y.new_tensor([1.0, 0.0]))
        return (x - observed).abs().sum(-1)

    p = replace(
        location,
        observed=y,
        mask=y.isfinite(),
        forward=simulate,
        bounds=y.new_tensor([[-0.5], [0.5]]),
        observation_operator=torch.abs,
    )
    result = sample_rejection_abc(
        p, _prior(y), num_proposals=256, seed=1, tolerance=1.0, distance=distance
    )
    assert 0 < len(calls[0]) == result.evaluations < 256
    assert result.acceptance_rate == result.evaluations / 256
    torch.testing.assert_close(result.samples, calls[0])
    torch.testing.assert_close(result.distances, y.new_ones(len(calls[0])))


def test_empty_acceptance_and_rng_replay(location):
    y = location.observed
    state = torch.get_rng_state()
    kwargs = dict(num_proposals=256, seed=23, tolerance=1.0, summary=_average)
    first = sample_rejection_abc(location, _prior(y), **kwargs)
    repeat = sample_rejection_abc(location, _prior(y), **kwargs)
    assert first.seed == 23 and len(first.samples)
    assert torch.equal(first.samples, repeat.samples)
    assert torch.equal(first.distances, repeat.distances)
    assert torch.equal(state, torch.get_rng_state())
    empty = sample_rejection_abc(location, _prior(y), num_proposals=128, seed=12, tolerance=0.0)
    assert empty.samples.shape == (0, 1) and empty.evaluations == 128
    excluded = replace(
        location, bounds=y.new_tensor([[-2.0], [-1.0]]), forward=lambda _: pytest.fail()
    )
    result = sample_rejection_abc(excluded, Independent(Uniform(y[:1], y[1:]), 1), **kwargs)
    assert result.evaluations == result.acceptance_rate == 0
    assert result.distances.shape == (0,)


def test_synthetic_joint_score_and_scalar_summary(location):
    theta = location.observed.new_tensor([0.5])
    state = torch.get_rng_state()
    f = gaussian_synthetic_log_likelihood
    joint = f(location, theta, num_replicates=50, seed=3)
    scalar = f(location, theta, num_replicates=50, seed=3, summary=_average)
    assert torch.equal(state, torch.get_rng_state())
    assert joint.seed == 3 and joint.evaluations == 50
    x = theta + torch.randn(50, 2, dtype=theta.dtype, generator=torch.Generator().manual_seed(3))
    centered = x - x.mean(0)
    cov = centered.mT @ centered / 49
    expected = MultivariateNormal(x.mean(0), cov).log_prob(location.observed)
    torch.testing.assert_close(joint.mean, x.mean(0))
    torch.testing.assert_close(joint.covariance, cov)
    torch.testing.assert_close(joint.log_likelihood, expected)
    z = _average(x)
    torch.testing.assert_close(scalar.covariance, z.var().reshape(1, 1))
    torch.testing.assert_close(
        scalar.log_likelihood, Normal(z.mean(), z.std()).log_prob(theta.new_tensor(1.0))
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"num_proposals": 0},
        {"seed": True},
        {"tolerance": -1},
        {"tolerance": float("inf")},
        {"summary": lambda z: z.sum(-1)},
        {"summary": lambda z: z.float()},
        {"summary": lambda z: z * torch.nan},
        {"distance": lambda x, y: x},
        {"distance": lambda x, y: -x[:, 0].abs()},
        {"distance": lambda x, y: x[:, 0] * torch.inf},
    ],
)
def test_invalid_abc_configuration_and_outputs(location, bad):
    config = dict(num_proposals=8, seed=7, tolerance=0.1)
    with pytest.raises(ValueError):
        sample_rejection_abc(location, _prior(location.observed), **(config | bad))


def test_synthetic_and_simulator_failures(location):
    y = location.observed
    theta = y[:1]
    f = gaussian_synthetic_log_likelihood
    with pytest.raises(ValueError, match="outnumber"):
        f(location, theta, num_replicates=2, seed=1)
    with pytest.raises(ValueError, match="one physical"):
        f(location, theta[None], num_replicates=5, seed=1)
    with pytest.raises(ValueError, match="positive definite"):
        f(replace(location, forward=lambda x: x.expand(-1, 2)), theta, num_replicates=4, seed=1)
    state = torch.get_rng_state()
    broken = replace(location, forward=lambda x: location.forward(x) * torch.nan)
    with pytest.raises(ValueError, match="forward output"):
        sample_rejection_abc(broken, _prior(y), num_proposals=8, seed=1, tolerance=1.0)
    assert torch.equal(state, torch.get_rng_state())


def test_singular_summary_rejected_without_jitter(location):
    def duplicate(x):
        return x[..., :1].expand(*x.shape[:-1], 2)

    # Exact unit sample variance keeps the singular Cholesky pivot at zero
    # across BLAS implementations.
    readings = location.observed.new_tensor([[-1.0, 2.0], [0.0, 0.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="positive definite"):
        gaussian_synthetic_log_likelihood(
            replace(location, forward=lambda _: readings),
            location.observed[:1],
            num_replicates=3,
            seed=2,
            summary=duplicate,
        )


def test_invalid_prior_and_summary_shape(location):
    y = location.observed
    with pytest.raises(ValueError, match="event shape"):
        sample_rejection_abc(location, Normal(y, 1.0), num_proposals=8, seed=3, tolerance=1.0)
    with pytest.raises(ValueError, match="dtype"):
        sample_rejection_abc(location, _prior(y.float()), num_proposals=8, seed=3, tolerance=1.0)
    with pytest.raises(ValueError, match="summaries"):
        gaussian_synthetic_log_likelihood(
            location, y[:1], num_replicates=4, seed=1, summary=lambda z: z[:1]
        )


def test_synthetic_density_under_change_of_units(location):
    problem = replace(location, observed=location.observed.float())
    theta = problem.observed[:1]
    scale = theta.new_tensor([1.0, 1e-4])
    original = gaussian_synthetic_log_likelihood(problem, theta, num_replicates=128, seed=7)
    converted = gaussian_synthetic_log_likelihood(
        problem, theta, num_replicates=128, seed=7, summary=lambda x: x * scale
    )
    torch.testing.assert_close(
        converted.covariance, original.covariance * scale.outer(scale), rtol=1e-5, atol=1e-13
    )
    torch.testing.assert_close(
        converted.log_likelihood, original.log_likelihood - scale.log().sum()
    )
