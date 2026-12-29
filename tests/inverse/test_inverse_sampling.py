"""Sampling smoke tests, including optional Pyro and ArviZ integrations."""

import pytest
import torch
from torch.distributions import Independent, LogNormal, Normal, transforms

from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    inverse_chain_diagnostics,
    sample_inverse_pyro,
)
from robotorchan.physics import calibration_split_rhat, sample_calibration_mcmc


@pytest.fixture
def target():
    # z = log(theta) ~ N(0, 1), y | z ~ N(z, 1), hence z | y=1 ~ N(1/2, 1/2).
    y = torch.ones(1, dtype=torch.double)
    zero = torch.zeros_like(y)
    return InversePosterior(
        problem=InverseProblem(parameter_dim=1, observed=y, forward=torch.log),
        prior=Independent(LogNormal(zero, 1.0), 1),
        noise=Independent(Normal(zero, 1.0), 1),
        transform=transforms.ExpTransform(),
    )


def test_metropolis_raw_target_and_replay(target):
    starts = torch.tensor([[-1.0], [2.0]], dtype=torch.double)

    def run():
        return sample_calibration_mcmc(
            target,
            starts,
            num_samples=500,
            warmup=100,
            proposal_scale=1.0,
            generator=torch.Generator().manual_seed(1000),
        )

    result = run()
    assert torch.equal(result.samples, run().samples)
    assert (result.acceptance_rate > 0).all()
    # Conservative smoke budget of 50 effective draws out of 1000.
    assert abs(result.samples.mean() - 0.5) < 5 * (0.5 / 50) ** 0.5
    assert abs(result.samples.var() - 0.5) < 5 * 0.5 * (2 / 49) ** 0.5


@pytest.mark.parametrize("method", ["hmc", "nuts"])
def test_pyro_exact_raw_posterior(target, method):
    pytest.importorskip("pyro")
    pytest.importorskip("arviz_stats")
    starts = torch.tensor([[-1.0], [2.0]], dtype=torch.double)
    state = torch.get_rng_state()
    result = sample_inverse_pyro(
        target,
        starts,
        method=method,
        seed=1000,
        warmup=100,
        num_samples=250,
        trajectory_length=torch.pi / 2 if method == "hmc" else None,
    )
    assert torch.equal(state, torch.get_rng_state())
    assert result.samples.shape == (2, 250, 1)
    assert result.samples.dtype == starts.dtype
    assert result.method == method and result.seed == 1000 and result.warmup == 100
    assert len(result.divergences) == len(result.evaluations) == 2
    assert all(0 <= i < 250 for chain in result.divergences for i in chain)
    assert all(n > 0 for n in result.evaluations)
    assert ((result.acceptance_rate > 0) & (result.acceptance_rate <= 1)).all()
    diag = inverse_chain_diagnostics(result.samples)
    assert diag.rhat.shape == diag.bulk_ess.shape == diag.tail_ess.shape == (1,)
    # Smoke tolerances use a conservative effective draw budget and Gaussian SEs.
    assert min(diag.bulk_ess, diag.tail_ess) >= 40
    assert abs(result.samples.mean() - 0.5) < 5 * (0.5 / 40) ** 0.5
    assert abs(result.samples.var() - 0.5) < 5 * 0.5 * (2 / 39) ** 0.5


def test_pyro_replay_and_independent_streams(target):
    pytest.importorskip("pyro")
    starts = torch.zeros(2, 1, dtype=torch.double)

    def run(seed):
        return sample_inverse_pyro(target, starts, seed=seed, warmup=30, num_samples=16).samples

    draws = run(42)
    assert torch.equal(draws, run(42))
    assert not torch.equal(draws, run(43))
    assert not torch.equal(draws[0], draws[1])


def test_rank_diagnostics_detect_scale_and_stuck_chains():
    pytest.importorskip("arviz_stats")
    x = torch.randn(4, 1000, 3, generator=torch.Generator().manual_seed(1000), dtype=torch.double)
    x[0, :, 1] = 0
    x[2:, :, 2] *= 10
    diag = inverse_chain_diagnostics(x)
    assert diag.rhat[0] < 1.01
    assert diag.bulk_ess[0] > 400 and diag.tail_ess[0] > 400
    assert diag.rhat[1].isinf() and diag.bulk_ess[1].isnan() and diag.tail_ess[1].isnan()
    assert calibration_split_rhat(x)[2] < 1.01
    assert diag.rhat[2] > 1.1


def test_bimodal_random_walk_fails_to_mix():
    pytest.importorskip("arviz_stats")
    starts = torch.tensor([[-2.0], [2.0]], dtype=torch.double)
    result = sample_calibration_mcmc(
        lambda t: -0.5 * ((t.square() - 4.0) / 0.1).square().sum(),
        starts,
        num_samples=400,
        warmup=50,
        proposal_scale=0.05,
        generator=torch.Generator().manual_seed(1000),
    )
    assert (result.samples.sign() == starts[:, None].sign()).all()
    diag = inverse_chain_diagnostics(result.samples)
    assert diag.rhat.item() > 1.1 and diag.bulk_ess.item() < 40


@pytest.mark.parametrize(
    "options",
    [
        {"method": "other"},
        {"num_samples": 3},
        {"warmup": -1},
        {"target_accept_prob": 1.0},
        {"seed": True},
        {"trajectory_length": 1.0},
        {"method": "hmc", "trajectory_length": 0.0},
    ],
)
def test_invalid_settings_do_not_require_pyro(target, options):
    with pytest.raises(ValueError, match="configuration"):
        sample_inverse_pyro(target, torch.zeros(1, 1, dtype=torch.double), **{"seed": 0, **options})


def test_invalid_inputs(target):
    with pytest.raises(ValueError, match="starts"):
        sample_inverse_pyro(target, torch.zeros(2, dtype=torch.double), seed=0)
    with pytest.raises(ValueError, match="finite"):
        inverse_chain_diagnostics(torch.full((2, 4, 1), torch.nan))


def test_invalid_potential_restores_rng(target):
    pytest.importorskip("pyro")
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match="potential"):
        sample_inverse_pyro(target, torch.tensor([[-1000.0]], dtype=torch.double), seed=0)
    assert torch.equal(state, torch.get_rng_state())
