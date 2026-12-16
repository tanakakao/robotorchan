import pytest
import torch

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.online import condition_temporal_gp, continue_temporal_svgp
from robotorchan.models.temporal.scalable import make_temporal_svgp
from robotorchan.models.temporal.state_space import StateSpaceMaternGP
from robotorchan.models.temporal.streaming import StreamingVariationalGP
from robotorchan.models.temporal.weighted import make_temporal_weighted_gp
from robotorchan.models.temporal.weighted_variational import (
    WeightedVariationalELBO,
    fit_temporal_weighted_svgp,
)
from robotorchan.temporal.kalman import kalman_filter
from robotorchan.temporal.online import (
    temporal_forgetting_weights,
    temporal_window_indices,
    weighted_observation_variance,
)
from robotorchan.temporal.state_space import matern_state_space


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_chunked_filter_matches_full(nu):
    times = torch.tensor([0.0, 0.2, 0.5, 0.9, 1.4, 2.0], dtype=torch.double)
    y = times.sin()
    y[3] = torch.nan
    noise = torch.linspace(0.01, 0.03, len(times), dtype=times.dtype)
    system = matern_state_space(times.new_tensor(0.5), times.new_tensor(1.0), nu=nu)
    full = kalman_filter(system, times, y, noise)
    first = kalman_filter(system, times[:3], y[:3], noise[:3], retain_history=False)
    later = kalman_filter(
        system,
        times[3:],
        y[3:],
        noise[3:],
        initial_state=(times[2], first.filtered_mean[-1], first.filtered_covariance[-1]),
    )
    torch.testing.assert_close(later.filtered_mean, full.filtered_mean[3:])
    torch.testing.assert_close(later.filtered_covariance, full.filtered_covariance[3:])
    torch.testing.assert_close(first.log_likelihood + later.log_likelihood, full.log_likelihood)
    with pytest.raises(ValueError, match="initial_state"):
        kalman_filter(
            system,
            times[2:],
            y[2:],
            noise[2:],
            initial_state=(times[2], first.filtered_mean[-1], first.filtered_covariance[-1]),
        )


def test_temporal_window_and_forgetting():
    times = torch.tensor([3.0, 0.0, 4.0, 2.0, 1.0], dtype=torch.double)
    assert temporal_window_indices(times, as_of=3.0, max_count=2).tolist() == [3, 0]
    assert temporal_window_indices(times, as_of=3.0, max_age=1.0).tolist() == [3, 0]
    assert temporal_window_indices(times, as_of=-1.0).numel() == 0
    weights = temporal_forgetting_weights(times, as_of=3.0, half_life=1.0)
    torch.testing.assert_close(weights, times.new_tensor([1.0, 0.125, 0.0, 0.5, 0.25]))
    with pytest.raises(ValueError, match="half_life"):
        temporal_forgetting_weights(times, as_of=3.0, half_life=0.0)


@pytest.mark.parametrize("fixed_noise", [False, True])
def test_state_space_append_matches_full(fixed_noise):
    x = torch.linspace(0, 1, 10, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    y[6] = torch.nan
    var = torch.full_like(y, 0.02) if fixed_noise else None
    options = {"lengthscale": 0.3, "outputscale": 1.0, "mean": 0.0}
    if not fixed_noise:
        options["noise_variance"] = 0.02
    model = StateSpaceMaternGP(x[:5], y[:5], None if var is None else var[:5], **options)
    model.eval()
    model.requires_grad_(False)
    model.prepare_future_prediction()
    model.append_observations(x[5:7], y[5:7], None if var is None else var[5:7])
    model.append_observations(x[7:], y[7:], None if var is None else var[7:])
    full = StateSpaceMaternGP(x, y, var, **options)
    query = x.new_tensor([[[1.1], [1.3]], [[1.2], [1.4]]]).requires_grad_()
    actual, expected = model.posterior(query), full.posterior(query)
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.mvn.covariance_matrix, expected.mvn.covariance_matrix)
    actual.mean.sum().backward()
    assert torch.isfinite(query.grad).all()
    torch.testing.assert_close(model.posterior(x[:2]).mean, full.posterior(x[:2]).mean)
    with pytest.raises(ValueError, match="initial_state"):
        model.append_observations(x[-1:], y[-1:], None if var is None else var[-1:])
    torch.testing.assert_close(model.raw_train_X, x)


def test_exact_online_conditioning_matches_full():
    x = torch.linspace(0, 1, 10, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    model = SingleTaskGP(x[:5], y[:5], outcome_transform=None)
    model.eval()
    updated = condition_temporal_gp(model, x[5:7], y[5:7])
    updated = condition_temporal_gp(updated, x[7:], y[7:])
    full = SingleTaskGP(x, y, outcome_transform=None)
    full.load_state_dict(model.state_dict())
    full.eval()
    query = x.new_tensor([[1.1], [1.3]])
    actual, expected = updated.posterior(query), full.posterior(query)
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.mvn.covariance_matrix, expected.mvn.covariance_matrix)
    assert model.train_inputs[0].shape[-2] == 5
    assert updated.train_inputs[0].shape[-2] == 10


@pytest.mark.parametrize("mixed", [False, True])
def test_svgp_replay_continuation(mixed):
    torch.manual_seed(11)
    x = torch.linspace(0, 1, 12, dtype=torch.double).unsqueeze(-1)
    if mixed:
        x = torch.cat((x, (torch.arange(len(x)) % 2).to(x).unsqueeze(-1)), dim=-1)
    y = x[:, :1].sin()
    model = make_temporal_svgp(
        x[:8],
        y[:8],
        num_inducing=4,
        cat_dims=[1] if mixed else None,
        learn_inducing_points=not mixed,
    )
    model.fit(epochs=2, batch_size=4)
    before = model.model.variational_strategy.inducing_points.detach().clone()
    updated = continue_temporal_svgp(model, x, y, epochs=2, batch_size=4)
    assert model.raw_train_X.shape[0] == 8
    torch.testing.assert_close(updated.raw_train_X, x)
    assert torch.isfinite(updated.posterior(x[-2:]).mean).all()
    if mixed:
        torch.testing.assert_close(updated.model.variational_strategy.inducing_points, before)


@pytest.mark.parametrize("mixed", [False, True])
def test_weighted_temporal_gp(mixed):
    x = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    if mixed:
        x = torch.cat((x, (torch.arange(len(x)) % 2).to(x).unsqueeze(-1)), dim=-1)
    var = torch.full_like(y, 0.02)
    model = make_temporal_weighted_gp(
        x, y, var, as_of=0.8, half_life=0.4, max_count=3, cat_dims=[1] if mixed else None
    )
    torch.testing.assert_close(model.raw_train_X, x[2:5])
    torch.testing.assert_close(
        model.raw_train_Yvar, var[2:5] / torch.exp2(-(0.8 - x[2:5, :1]) / 0.4)
    )
    model.eval()
    assert torch.isfinite(model.posterior(x[-2:]).mean).all()


def test_weighted_gp_matches_power_likelihood():
    x = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    var = torch.full_like(y, 0.03)
    model = make_temporal_weighted_gp(x, y, var, as_of=1.0, half_life=0.5)
    model.eval()
    query = x.new_tensor([[0.4], [1.2]])
    with torch.no_grad():
        k = model.covar_module(x).to_dense()
        cross = model.covar_module(query, x).to_dense()
        kqq = model.covar_module(query).to_dense()
        weights = torch.exp2(-(1.0 - x[:, 0]) / 0.5)
        c = k + torch.diag(var[:, 0] / weights)
        mean = model.mean_module(query) + cross @ torch.linalg.solve(
            c, y[:, 0] - model.mean_module(x)
        )
        cov = kqq - cross @ torch.linalg.solve(c, cross.T)
        posterior = model.posterior(query)
    torch.testing.assert_close(posterior.mean[:, 0], mean)
    torch.testing.assert_close(posterior.mvn.covariance_matrix, cov)


def test_weighted_elbo_reference():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    model = make_temporal_svgp(x, y, num_inducing=4)
    output = model.model(x)
    native = model.make_mll()(output, y[:, 0])
    weighted = WeightedVariationalELBO(model.likelihood, model.model, num_data=len(x))
    ones = torch.ones_like(y[:, 0])
    torch.testing.assert_close(weighted(output, y[:, 0], weights=ones), native)
    weights = torch.linspace(0.1, 1, len(x), dtype=x.dtype)
    terms = model.likelihood.expected_log_prob(y[:, 0], output)
    expected = native + ((weights - 1) * terms).mean()
    actual = weighted(output, y[:, 0], weights=weights)
    torch.testing.assert_close(actual, expected)
    (-actual).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("mixed", [False, True])
def test_weighted_svgp_replay(mixed):
    x = torch.linspace(0, 1, 12, dtype=torch.double).unsqueeze(-1)
    if mixed:
        x = torch.cat((x, (torch.arange(len(x)) % 2).to(x).unsqueeze(-1)), dim=-1)
    y = x[:, :1].sin()
    model = make_temporal_svgp(
        x[:6],
        y[:6],
        num_inducing=3,
        cat_dims=[1] if mixed else None,
        learn_inducing_points=not mixed,
    )
    model.fit(epochs=2)
    before = model.model.variational_strategy.inducing_points.detach().clone()
    updated = fit_temporal_weighted_svgp(
        model, x, y, as_of=0.9, half_life=0.2, max_count=5, epochs=2, batch_size=3
    )
    torch.testing.assert_close(updated.raw_train_X, x[5:10])
    torch.testing.assert_close(model.raw_train_X, x[:6])
    assert torch.isfinite(updated.posterior(x[-2:]).mean).all()
    if mixed:
        torch.testing.assert_close(updated.model.variational_strategy.inducing_points, before)


@pytest.mark.parametrize("mixed", [False, True])
def test_streaming_variational_chunk_equivalence(mixed):
    torch.manual_seed(21)
    x = torch.linspace(0, 1, 12, dtype=torch.double).unsqueeze(-1)
    if mixed:
        x = torch.cat((x, (torch.arange(len(x)) % 2).to(x).unsqueeze(-1)), dim=-1)
    y = x[:, :1].sin()
    model = make_temporal_svgp(
        x[:6],
        y[:6],
        num_inducing=4,
        cat_dims=[1] if mixed else None,
        learn_inducing_points=False,
    )
    model.fit(epochs=3)
    sequential = StreamingVariationalGP(model)
    batch = StreamingVariationalGP(model)
    sequential.append_observations(x[6:9], y[6:9])
    sequential.append_observations(x[9:], y[9:])
    batch.append_observations(x[6:], y[6:])
    torch.testing.assert_close(sequential.precision, batch.precision)
    torch.testing.assert_close(sequential.natural_mean, batch.natural_mean)
    query = x[-4:].reshape(2, 2, -1).clone().requires_grad_()
    actual, expected = sequential.posterior(query), batch.posterior(query)
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.mvn.covariance_matrix, expected.mvn.covariance_matrix)
    actual.mean.sum().backward()
    assert torch.isfinite(query.grad).all()
    assert sequential.inducing_points.shape[0] == 4


def test_streaming_forgetting_resets_old_information():
    x = torch.linspace(0, 1, 10, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    model = make_temporal_svgp(x[:5], y[:5], num_inducing=3)
    model.fit(epochs=3)
    a, b = StreamingVariationalGP(model), StreamingVariationalGP(model)
    a.append_observations(x[5:8], y[5:8])
    a.append_observations(x[8:], y[8:], forgetting=0.0)
    b.append_observations(x[8:], y[8:], forgetting=0.0)
    torch.testing.assert_close(a.precision, b.precision)
    torch.testing.assert_close(a.natural_mean, b.natural_mean)
    with pytest.raises(ValueError, match="forgetting"):
        a.append_observations(x[8:], y[8:], forgetting=1.1)


def test_streaming_elapsed_forgetting_chunk_equivalence():
    x = torch.arange(10, dtype=torch.double).unsqueeze(-1) / 10
    y = x.sin()
    model = make_temporal_svgp(x[:4], y[:4], num_inducing=3)
    model.fit(epochs=3)
    sequential, batch = StreamingVariationalGP(model), StreamingVariationalGP(model)
    sequential.append_elapsed_observations(
        x[4:7], y[4:7], previous_as_of=0.3, as_of=0.65, half_life=0.2
    )
    sequential.append_elapsed_observations(
        x[7:], y[7:], previous_as_of=0.65, as_of=1.0, half_life=0.2
    )
    batch.append_elapsed_observations(x[4:], y[4:], previous_as_of=0.3, as_of=1.0, half_life=0.2)
    torch.testing.assert_close(sequential.precision, batch.precision)
    torch.testing.assert_close(sequential.natural_mean, batch.natural_mean)
    torch.testing.assert_close(sequential.posterior(x).mean, batch.posterior(x).mean)
    with pytest.raises(ValueError, match="New times"):
        batch.append_elapsed_observations(
            x[7:], y[7:], previous_as_of=1.0, as_of=1.1, half_life=0.2
        )


def test_streaming_zero_observation_weight():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    y = x.sin()
    model = make_temporal_svgp(x[:4], y[:4], num_inducing=3)
    model.fit(epochs=2)
    streaming = StreamingVariationalGP(model)
    precision = streaming.precision.clone()
    natural_mean = streaming.natural_mean.clone()
    streaming.append_observations(x[4:], y[4:], weights=x.new_zeros(4))
    torch.testing.assert_close(streaming.precision, precision)
    torch.testing.assert_close(streaming.natural_mean, natural_mean)


def test_weighted_observation_variance_is_model_independent():
    variance = torch.tensor([[0.02, 0.04], [0.03, 0.06]], dtype=torch.double)
    weights = variance.new_tensor([0.5, 1.0])
    torch.testing.assert_close(
        weighted_observation_variance(variance, weights),
        variance.new_tensor([[0.04, 0.08], [0.03, 0.06]]),
    )
    with pytest.raises(ValueError, match="positive and finite"):
        weighted_observation_variance(variance, weights.new_tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="aligned"):
        weighted_observation_variance(variance, weights.float())
    with pytest.raises(ValueError, match="positive and finite"):
        weighted_observation_variance(-variance, weights)
