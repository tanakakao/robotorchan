"""Joint alignment, observation units and SMC weighting across optional renderers."""

import json
from dataclasses import replace

import pytest
import torch
from torch.distributions import MultivariateNormal

from robotorchan import visualization as viz
from robotorchan.inverse import (
    InversePosterior,
    InverseProblem,
    LinearObservation,
    sample_inverse_smc,
    sample_rejection_abc,
)


@pytest.fixture(scope="module")
def posterior():
    eye = torch.eye(2, dtype=torch.double)
    problem = InverseProblem(
        parameter_dim=2, observed=eye.new_tensor([1.0, 2.0]), forward=LinearObservation(eye)
    )
    return InversePosterior(
        problem=problem, prior=MultivariateNormal(eye.new_zeros(2), eye), noise=eye
    )


@pytest.fixture(scope="module")
def smc(posterior):
    return sample_inverse_smc(posterior, seed=3, num_particles=128)


def test_pair_preserves_chains_and_accepts_abc(posterior):
    x = torch.tensor([[[3.0, 1.0], [2.0, 4.0]], [[1.0, 8.0], [0.0, 6.0]]])
    data = viz.prepare_parameter_pair_data(x, parameters=(1, 0))
    assert data.series[0].x == (1, 4)
    assert data.series[0].y == (3, 2)
    assert data.series[1].y == (1, 0)
    assert data.xlabel == "Parameter 1"
    result = sample_rejection_abc(
        posterior.problem, posterior.prior, seed=9, num_proposals=16, tolerance=10
    )
    assert viz.prepare_parameter_pair_data(result).series[0].x == tuple(
        result.samples[:, 0].tolist()
    )
    assert viz.prepare_parameter_posterior_data(result) == viz.prepare_parameter_posterior_data(
        result.samples
    )
    with pytest.raises(ValueError):
        viz.prepare_calibration_trace_data(result)


def test_final_mass_omits_zero_and_pools_ties(smc):
    p = torch.tensor([[2.0, 0.0], [0.0, 0.0], [0.0, 2.0], [100.0, 100.0]])
    result = replace(smc, particles=p, weights=p.new_tensor([2.0, 1.0, 5.0, 0.0]))
    state = torch.random.get_rng_state()
    cdf = viz.prepare_parameter_posterior_data(result).series[0]
    assert cdf.x == (0, 2)
    assert cdf.y == pytest.approx((0.75, 1))
    field = viz.prepare_parameter_pair_data(result, bins=2)
    assert field.x == field.y == (0.5, 1.5)
    torch.testing.assert_close(torch.tensor(field.z), torch.tensor([[1.0, 2.0], [5.0, 0.0]]) / 8)
    json.dumps(field.to_dict(), allow_nan=False)
    assert torch.equal(torch.random.get_rng_state(), state)
    with pytest.raises(ValueError, match="bins"):
        viz.prepare_parameter_pair_data(result)


@pytest.mark.parametrize("weights", [[1.0], [-1.0, 2.0], [0.0, 0.0], [1.0, float("nan")]])
def test_invalid_weights(smc, weights):
    with pytest.raises(ValueError, match="weights"):
        viz.prepare_parameter_posterior_data(
            replace(smc, particles=smc.particles[:2], weights=smc.weights.new_tensor(weights))
        )


@pytest.mark.parametrize(
    "options",
    [dict(parameters=p) for p in ((0, 0), (1, 2), (-1, 0), (True, 0), (0,))]
    + [dict(bins=1), dict(bins=2.5)],
)
def test_invalid_pair(options):
    with pytest.raises(ValueError):
        viz.prepare_parameter_pair_data(torch.ones(2, 2), **options)


def test_predictive_quantiles_in_observation_units():
    draws = torch.arange(12.0).reshape(2, 2, 3)
    obs = torch.tensor([1.0, float("nan"), 9.0])
    data = viz.prepare_posterior_predictive_data(
        draws, obs, coordinates=[1.0, 3.0, 7.0], interval=0.5
    )
    pred, points = data.series
    assert pred.x == (1, 3, 7)
    assert pred.lower == (2.25, 3.25, 4.25)
    assert pred.y == (4.5, 5.5, 6.5)
    assert pred.upper == (6.75, 7.75, 8.75)
    assert points.x == (1, 7) and points.y == (1, 9)
    json.dumps(data.to_dict(), allow_nan=False)
    with pytest.raises(ValueError):
        viz.plot_posterior_predictive(data=data, interval=0.9)


@pytest.mark.parametrize("obs", [[float("nan")] * 2, [1.0, float("inf")], [1.0]])
def test_invalid_predictive_observations(obs):
    with pytest.raises(ValueError):
        viz.prepare_posterior_predictive_data(torch.ones(4, 2), torch.tensor(obs))


def test_smc_history_and_final_weights(smc):
    history, marks = viz.prepare_smc_ess_data(smc).series
    assert history.x == tuple(smc.temperatures.tolist())
    assert history.y == pytest.approx((1 / smc.stage_weights.square().sum(-1)).tolist())
    assert marks.x == tuple(smc.temperatures[smc.resampled].tolist())
    assert sum(map(sum, viz.prepare_parameter_pair_data(smc, bins=4).z)) == pytest.approx(1.0)
    one = replace(
        smc,
        temperatures=smc.temperatures[-1:],
        effective_sample_size=smc.effective_sample_size[-1:],
        resampled=torch.tensor([False]),
    )
    assert viz.prepare_smc_ess_data(one).series[0].kind == "scatter"
    with pytest.raises(ValueError):
        viz.prepare_smc_ess_data(replace(smc, temperatures=smc.temperatures.flip(0)))
    with pytest.raises(ValueError):
        viz.plot_smc_ess(smc, data=viz.prepare_smc_ess_data(smc))
    with pytest.raises(ValueError):
        viz.plot_parameter_pair(data=viz.prepare_parameter_pair_data(smc, bins=2), bins=3)


def test_inverse_matplotlib(smc):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, axes = plt.subplots(2, 2)
    try:
        assert viz.plot_parameter_pair(smc, bins=4, ax=axes[0, 0]) is axes[0, 0]
        assert viz.plot_parameter_pair(torch.eye(2), ax=axes[0, 1]) is axes[0, 1]
        assert viz.plot_smc_ess(smc, ax=axes[1, 0]) is axes[1, 0]
        assert (
            viz.plot_posterior_predictive(torch.eye(2), torch.ones(2), ax=axes[1, 1]) is axes[1, 1]
        )
    finally:
        plt.close(fig)


def test_inverse_plotly(smc):
    go = pytest.importorskip("plotly.graph_objects")
    field = viz.prepare_parameter_pair_data(smc, bins=4)
    fig = go.Figure()
    assert viz.plot_parameter_pair(data=field, backend="plotly", fig=fig) is fig
    assert fig.data[0].type == "heatmap"
    assert len(viz.plot_smc_ess(smc, backend="plotly").data) == 2
    assert (
        len(viz.plot_posterior_predictive(torch.eye(2), torch.ones(2), backend="plotly").data) >= 2
    )


def test_single_reading_has_visible_quantile_markers():
    data = viz.prepare_posterior_predictive_data(torch.tensor([[0.0], [2.0]]), torch.ones(1))
    assert all(series.kind == "scatter" for series in data.series)
    assert [series.y[0] for series in data.series] == pytest.approx([0.1, 1.0, 1.9, 1.0])


@pytest.mark.parametrize(
    "options", [dict(coordinates=[1, 1]), dict(interval=1.1), dict(interval=float("nan"))]
)
def test_invalid_predictive_settings(options):
    with pytest.raises(ValueError):
        viz.prepare_posterior_predictive_data(torch.eye(2), torch.ones(2), **options)
