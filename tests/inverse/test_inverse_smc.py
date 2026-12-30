from dataclasses import replace

import pytest
import torch
from torch.distributions import Independent, Normal, Uniform, transforms

from robotorchan.inverse import InversePosterior, InverseProblem, sample_inverse_smc
from robotorchan.physics import fit_calibration_variational


@pytest.fixture
def target():
    y = torch.ones(1, dtype=torch.double)
    return InversePosterior(
        problem=InverseProblem(
            parameter_dim=2, observed=y, forward=lambda t: t.sum(-1, keepdim=True)
        ),
        prior=Independent(Normal(y.new_zeros(2), 1.0), 1),
        noise=Independent(Normal(y.new_zeros(1), 0.5), 1),
    )


def test_tempering_diagnostics_and_replay(target):
    state = torch.get_rng_state()
    result = sample_inverse_smc(target, seed=1000, num_particles=512)
    assert torch.equal(state, torch.get_rng_state())
    repeat = sample_inverse_smc(target, seed=1000, num_particles=512)
    assert torch.equal(result.particles, repeat.particles)
    assert torch.equal(result.weights, repeat.weights)
    assert result.seed == 1000
    beta = result.temperatures
    assert len(beta) > 1 and beta[0] > 0 and beta[-1] == 1
    assert (beta.diff() > 0).all()
    assert torch.equal(result.resampled, beta < 1)
    assert result.evaluations == 512 * (1 + 2 * (len(beta) - 1))
    assert len(result.acceptance_rates) == len(beta) - 1
    assert ((result.acceptance_rates > 0) & (result.acceptance_rates < 1)).all()
    torch.testing.assert_close(result.stage_weights.sum(-1), torch.ones_like(beta))
    torch.testing.assert_close(result.weights, result.stage_weights[-1])
    ess = result.effective_sample_size
    torch.testing.assert_close(ess, 1 / result.stage_weights.square().sum(-1))
    torch.testing.assert_close(ess[:-1], torch.full_like(ess[:-1], 0.8 * 512))
    assert ess[-1] >= 0.8 * 512


def _check_mc_average(estimates, expected):
    # Independent runs capture resampling dependence within each population.
    runs = torch.stack(estimates)
    error = (runs.mean(0) - expected).abs()
    assert (error <= 6 * runs.std(0) / len(runs) ** 0.5 + 1e-8).all()


def test_correlated_posterior_and_mean_field_limitation(target):
    # Precision I + 4 * 11^T. Reverse KL uses reciprocal diagonal precision.
    estimates = []
    for seed in range(1000, 1012):
        result = sample_inverse_smc(target, seed=seed, num_particles=2048)
        x, w = result.particles, result.weights
        mean = w @ x
        centered = x - mean
        covariance = centered.mT @ (w[:, None] * centered)
        estimates.append(torch.cat((mean, covariance.flatten())))
    y = target.problem.observed
    _check_mc_average(estimates, y.new_tensor([4, 4, 5, -4, -4, 5]) / 9)
    vi = fit_calibration_variational(
        target,
        y.new_zeros(2),
        num_steps=250,
        mc_samples=16,
        generator=torch.Generator().manual_seed(1000),
    )
    assert torch.isfinite(vi.elbo_history).all()
    assert vi.elbo_history[-25:].mean() > vi.elbo_history[:25].mean()
    assert vi.posterior.covariance_matrix[0, 1] == 0
    assert (vi.posterior.variance < 5 / 9).all()


def test_symmetric_modes_against_quadrature():
    y = torch.tensor([4.0], dtype=torch.double)
    target = InversePosterior(
        problem=InverseProblem(parameter_dim=1, observed=y, forward=torch.square),
        prior=Independent(Normal(y.new_zeros(1), 2.0), 1),
        noise=Independent(Normal(y.new_zeros(1), 0.2), 1),
    )
    grid = torch.linspace(-6, 6, 12001, dtype=y.dtype)
    log_density = -0.5 * ((grid.square() - 4) / 0.2).square() - grid.square() / 8
    second = log_density.softmax(0) @ grid.square()
    estimates = []
    for seed in range(1000, 1012):
        result = sample_inverse_smc(target, seed=seed, num_particles=2048)
        x, w = result.particles[:, 0], result.weights
        mass = w[x > 0].sum()
        assert 0 < mass < 1
        estimates.append(torch.stack((mass, w @ x.square())))
    _check_mc_average(estimates, torch.stack((y.new_tensor(0.5), second)))


def test_one_stage_uses_physical_prior_without_raw_jacobian(target):
    y = target.problem.observed
    flat = replace(
        target,
        problem=replace(target.problem, forward=lambda t: t[..., :1] * 0),
        transform=transforms.AffineTransform(2.0, 3.0),
    )
    result = sample_inverse_smc(flat, seed=17, num_particles=64)
    expected = torch.randn(64, 2, dtype=y.dtype, generator=torch.Generator().manual_seed(17))
    torch.testing.assert_close(result.particles, expected)
    assert result.temperatures.tolist() == [1.0]
    assert result.resampled.tolist() == [False]
    assert result.acceptance_rates.numel() == 0
    torch.testing.assert_close(result.weights, y.new_full((64,), 1 / 64))


def test_box_and_zero_likelihood_exclusions(target):
    y = target.problem.observed
    calls = []

    def forward(t):
        assert (t.abs() <= 1).all()
        calls.append(len(t))
        return t[..., :1]

    p = replace(target.problem, forward=forward, bounds=y.new_tensor([[-1.0, -1.0], [1.0, 1.0]]))
    noise = Independent(Uniform(y.new_zeros(1), y.new_ones(1)), 1)
    result = sample_inverse_smc(replace(target, problem=p, noise=noise), seed=19, num_particles=512)
    assert sum(calls) == result.evaluations
    assert result.resampled.tolist() == [True]
    assert (result.particles[:, 0] > 0).all()
    assert (result.particles.abs() <= 1).all()
    torch.testing.assert_close(result.weights, y.new_full((512,), 1 / 512))


def test_impossible_likelihood_and_exhausted_schedule_restore_rng(target):
    state = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="max_stages"):
        sample_inverse_smc(target, seed=0, max_stages=1)
    y = target.problem.observed
    noise = Independent(Uniform(y.new_zeros(1), y.new_ones(1)), 1)
    p = replace(target.problem, forward=lambda t: t[..., :1] * 0 + 2)
    with pytest.raises(RuntimeError, match="finite likelihood"):
        sample_inverse_smc(replace(target, problem=p, noise=noise), seed=0)
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_particles": 1},
        {"seed": True},
        {"ess_fraction": 1.0},
        {"ess_fraction": 0.0},
        {"max_stages": 0},
        {"move_steps": 0},
    ],
)
def test_invalid_smc_options(target, kwargs):
    with pytest.raises(ValueError, match="configuration"):
        sample_inverse_smc(target, **{"seed": 0, **kwargs})


def test_float32_small_likelihoods_are_normalized_in_log_space():
    y = torch.tensor([1000.0], dtype=torch.float32)
    zero = torch.zeros_like(y)
    target = InversePosterior(
        problem=InverseProblem(parameter_dim=1, observed=y, forward=lambda t: t * 0.0001),
        prior=Independent(Normal(zero, 1.0), 1),
        noise=Independent(Normal(zero, 1.0), 1),
    )
    result = sample_inverse_smc(target, seed=7, num_particles=128)
    raw = target.log_likelihood(result.particles)
    assert raw.exp().sum() == 0
    assert result.weights.dtype == result.particles.dtype == y.dtype
    torch.testing.assert_close(result.weights, raw.double().softmax(0).float())


def test_simulator_failure_propagates(target):
    problem = replace(target.problem, forward=lambda t: t[..., :1] * torch.nan)
    with pytest.raises(ValueError, match="finite"):
        sample_inverse_smc(replace(target, problem=problem), seed=0)
