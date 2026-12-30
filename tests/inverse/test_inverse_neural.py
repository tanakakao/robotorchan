"""Optional sbi estimators and core input checks."""

from dataclasses import replace
from importlib.util import find_spec
from math import isfinite

import pytest
import torch
from torch.distributions import Independent, Normal, Uniform

from robotorchan.inverse import InverseProblem, fit_inverse_sbi


@pytest.fixture
def data():
    y = torch.tensor([0.0, 2.0], dtype=torch.float32)

    def simulate(theta):
        return theta + torch.randn(len(theta), 2, dtype=theta.dtype)

    problem = InverseProblem(parameter_dim=1, observed=y, forward=simulate)
    return problem, Independent(Normal(y.new_zeros(1), 1.0), 1)


def test_optional_backend_absent(data):
    if find_spec("sbi") is not None:
        pytest.skip("Runs in the core environment without sbi.")
    with pytest.raises(ImportError, match="inverse-sbi"):
        fit_inverse_sbi(*data, method="SNPE", num_simulations=100, seed=1)


def test_prior_event_support_and_configuration(data):
    p, prior = data
    options = dict(method="SNPE", num_simulations=100, seed=1)
    with pytest.raises(ValueError, match="event shape"):
        fit_inverse_sbi(p, prior.base_dist, **options)
    bounds = p.observed.new_tensor([[-10.0], [10.0]])
    with pytest.raises(ValueError, match="interval support"):
        fit_inverse_sbi(replace(p, bounds=bounds), prior, **options)
    with pytest.raises(ValueError, match="float32"):
        fit_inverse_sbi(replace(p, observed=p.observed.double()), prior, **options)
    for invalid in (
        dict(method="abc"),
        dict(num_simulations=1),
        dict(seed=-1),
        dict(max_num_epochs=0),
    ):
        with pytest.raises(ValueError):
            fit_inverse_sbi(p, prior, **(options | invalid))


@pytest.mark.parametrize("method", ["SNPE", "SNLE", "SNRE"])
def test_native_posteriors_from_identical_prior_pairs(data, method):
    pytest.importorskip("sbi")
    from sbi.inference import DirectPosterior, MCMCPosterior

    p, prior = data
    calls = []

    def record(theta):
        calls.append(theta.clone())
        return p.forward(theta)

    state = torch.get_rng_state()
    kwargs = dict(method=method, num_simulations=128, seed=42, max_num_epochs=2)
    fit = fit_inverse_sbi(replace(p, forward=record), prior, **kwargs)
    assert torch.equal(state, torch.get_rng_state())
    assert fit.evaluations == 128 and len(calls) == 1 and fit.seed == 42
    torch.testing.assert_close(
        calls[0], torch.randn(128, 1, generator=torch.Generator().manual_seed(42))
    )
    assert fit.method == method and fit.epochs_trained == 2 and not fit.converged
    assert isfinite(fit.best_validation_loss)
    assert isinstance(fit.posterior, DirectPosterior if method == "SNPE" else MCMCPosterior)
    torch.testing.assert_close(fit.posterior.default_x, p.observed[None])
    query = p.observed.new_tensor([[-0.1], [0.5], [1.0]])
    scores = fit.posterior.potential(query)
    assert scores.shape == (3,) and torch.isfinite(scores).all()
    replay = fit_inverse_sbi(p, prior, **kwargs)
    torch.testing.assert_close(replay.posterior.potential(query), scores)
    if method == "SNPE":
        assert fit.posterior.sample((5,), show_progress_bars=False).shape == (5, 1)


def test_mask_operator_summary_and_extrapolation(data):
    pytest.importorskip("sbi")
    p, _ = data
    y = p.observed.new_tensor([0.1, float("nan"), 100.0])
    p = replace(
        p,
        observed=y,
        mask=y.isfinite(),
        bounds=y.new_tensor([[0.0], [1.0]]),
        observation_operator=lambda x: torch.cat((x, x[:, :1]), -1),
    )
    prior = Independent(Uniform(y.new_zeros(1), y.new_ones(1), validate_args=True), 1)
    fit = fit_inverse_sbi(
        p,
        prior,
        method="SNPE",
        seed=4,
        num_simulations=128,
        summary=lambda x: x.mean(-1, keepdim=True),
        max_num_epochs=1,
    )
    torch.testing.assert_close(fit.observed, y.new_tensor([50.05]))
    assert fit.outside_training_range.tolist() == [True]
    # sbi.process_prior must leave the caller's torch distribution intact.
    with pytest.raises(ValueError):
        prior.log_prob(y.new_tensor([-1.0]))


def test_failed_simulations_and_malformed_prior_do_not_enter_training(data):
    pytest.importorskip("sbi")
    p, prior = data
    options = dict(method="SNLE", num_simulations=64, seed=12)
    with pytest.raises(ValueError, match="dtype"):
        fit_inverse_sbi(p, Independent(Normal(p.observed[:1].double(), 1.0), 1), **options)
    with pytest.raises(ValueError, match="finite"):
        fit_inverse_sbi(replace(p, forward=lambda t: p.forward(t) * torch.nan), prior, **options)
    with pytest.raises(ValueError, match="constant"):
        fit_inverse_sbi(p, prior, summary=torch.zeros_like, **options)
    with pytest.raises(ValueError, match="summaries"):
        fit_inverse_sbi(p, prior, summary=lambda x: x.mean(), **options)


def test_incompatible_network_dtype_fails_before_simulation(data):
    problem, prior = data
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.double)
        with pytest.raises(ValueError, match="default dtype"):
            fit_inverse_sbi(
                replace(problem, forward=lambda _: pytest.fail("unexpected simulation")),
                prior,
                method="SNPE",
                seed=0,
                num_simulations=128,
            )
        assert torch.get_default_dtype() == torch.double
    finally:
        torch.set_default_dtype(original)
