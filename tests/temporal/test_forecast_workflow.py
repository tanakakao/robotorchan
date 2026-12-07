"""Verify workflow forecasts preserve native prediction contracts."""

import pytest
import torch

from robotorchan.models import create_model
from robotorchan.temporal.forecast import ForecastResult
from robotorchan.temporal.kernels import make_temporal_kernel
from robotorchan.workflow import backtest_forecast, forecast


class _Posterior:
    def __init__(self, X):
        self.mean = X[..., :1]
        self.variance = torch.ones_like(self.mean)

    def rsample(self, sample_shape):
        return self.mean.expand(*sample_shape, *self.mean.shape)


class _Regression:
    def posterior(self, X, *, observation_noise=False):
        return _Posterior(X)


class _Classification:
    num_classes = 3

    def predict_proba(self, X):
        return X.new_full((*X.shape[:-1], 3), 1 / 3)


def test_joint_workflow_preserves_native_moments_and_samples():
    X = torch.tensor([[1.0], [2.0]])
    result = forecast(_Regression(), X, num_samples=4)
    assert isinstance(result, ForecastResult)
    torch.testing.assert_close(result.mean, X)
    torch.testing.assert_close(result.samples, X.expand(4, 2, 1))


def test_scenario_workflow_preserves_mixture_variance():
    X = torch.tensor([[[1.0]], [[3.0]]])
    result = forecast(_Regression(), X, method="scenario")
    torch.testing.assert_close(result.mean, torch.tensor([[2.0]]))
    torch.testing.assert_close(result.variance, torch.tensor([[2.0]]))


def test_classification_workflow_preserves_probability_space():
    X = torch.tensor([[1.0], [2.0]])
    result = forecast(_Classification(), X, method="classification")
    torch.testing.assert_close(result.probabilities, torch.full((2, 3), 1 / 3))


def test_forecast_rejects_unknown_method():
    with pytest.raises(ValueError, match="Unknown forecast method"):
        forecast(_Regression(), method="unknown")


def test_direct_workflow_preserves_horizon_validation():
    with pytest.raises(ValueError, match="Model outputs"):
        forecast(_Regression(), torch.ones(2, 1), method="direct", horizons=2)


def test_backtest_workflow_masks_delayed_observations():
    times = torch.arange(5, dtype=torch.double)
    values = times[:, None].clone()
    available = times.clone()
    available[1] = 3
    seen = []

    def predictor(past_times, past, future):
        seen.append(past.clone())
        assert past_times[-1] < future[0]
        return forecast(_Regression(), future[:, None], num_samples=4)

    result = backtest_forecast(
        times,
        values,
        predictor=predictor,
        origins=[1, 3],
        horizons=1,
        available_times=available,
    )
    assert torch.isnan(seen[0][1]).all()
    assert seen[1][1].item() == 1
    torch.testing.assert_close(result.forecast.mean, result.targets)
    assert result.forecast.samples.shape == (4, 2, 1, 1)


@pytest.mark.parametrize("kind", ["multiclass", "ordinal"])
def test_backtest_workflow_preserves_classification_probabilities(kind):
    times = torch.arange(5, dtype=torch.double)
    labels = torch.tensor([0, 1, 2, 0, 1])
    available = times.clone()
    available[1] = 3

    def predictor(past_times, past, future):
        if past_times[-1] == 1:
            assert torch.isnan(past[-1])
        return forecast(_Classification(), future[:, None], method="classification")

    result = backtest_forecast(
        times,
        labels,
        predictor=predictor,
        observation_kind=kind,
        num_classes=3,
        origins=[1, 2],
        horizons=2,
        available_times=available,
    )
    torch.testing.assert_close(result.probabilities, times.new_full((2, 2, 3), 1 / 3))


def test_backtest_workflow_rejects_inconsistent_binary_class_count():
    with pytest.raises(ValueError, match="two classes"):
        backtest_forecast(
            torch.arange(4.0),
            torch.zeros(4),
            predictor=lambda *args: None,
            observation_kind="binary",
            num_classes=3,
        )


def test_factory_fitted_gp_backtest_excludes_delayed_and_future_values():
    torch.manual_seed(21)
    times = torch.linspace(0, 1, 10, dtype=torch.double)
    values = times.mul(3).sin()[:, None]
    available = times.clone()
    available[2] = times[5]
    retained = []

    def predictor(past_times, past, future):
        valid = torch.isfinite(past).all(-1)
        X = torch.stack((past_times[valid], past_times[valid].square()), dim=-1)
        model = create_model("make_dynamic_gp", X, past[valid], decision_time=past_times[-1])
        torch.testing.assert_close(model.raw_train_Y, past[valid])
        retained.append(model.raw_train_X[:, 0].clone())
        model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
        model.eval()
        query = torch.stack((future, future.square()), dim=-1)
        with torch.no_grad():
            result = forecast(model, query, num_samples=8)
            native = model.posterior(query)
            torch.testing.assert_close(result.mean, native.mean)
            torch.testing.assert_close(result.variance, native.variance)
        return result

    result = backtest_forecast(
        times, values, predictor=predictor, origins=[4, 6], horizons=2, available_times=available
    )
    assert not (retained[0] == times[2]).any()
    assert (retained[1] == times[2]).any()
    assert retained[0].max() <= times[4]
    assert retained[1].max() <= times[6]
    assert result.forecast.samples.shape == (8, 2, 2, 1)
    assert torch.isfinite(result.metrics.rmse).all()
    assert torch.isfinite(result.metrics.crps).all()


@pytest.mark.parametrize(
    "name,classes",
    [
        ("BinarySingleTaskGPClassifier", 2),
        ("MulticlassSingleTaskGPClassifier", 3),
        ("OrdinalSingleTaskGPClassifier", 3),
    ],
)
def test_factory_fitted_classifier_forecast(name, classes):
    torch.manual_seed(21)
    X = torch.linspace(0, 1, 12, dtype=torch.double)[:, None]
    y = torch.arange(len(X)) % classes
    kwargs = {"num_classes": classes} if classes > 2 else {}
    model = create_model(
        name,
        X[:9],
        y[:9],
        inducing_points=X[:9:3].clone(),
        learn_inducing_points=False,
        covar_module=make_temporal_kernel("matern").double(),
        **kwargs,
    )
    model.fit(epochs=2)
    model.eval()
    with torch.no_grad():
        result = forecast(model, X[9:], method="classification", num_samples=16, sample_labels=True)
    assert result.probabilities.shape == (3, classes)
    assert result.label_samples.shape == (16, 3)
    torch.testing.assert_close(result.probabilities.sum(-1), X.new_ones(3))
    assert torch.isfinite(result.probability_samples).all()


def test_factory_direct_forecast_preserves_horizon_major_outputs():
    X = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    Y = torch.cat((X.sin(), X.cos()), dim=-1)
    model = create_model("SingleTaskGP", X[:8], Y[:8]).eval()
    result = forecast(model, X[8:], method="direct", horizons=2, num_samples=8)
    native = model.posterior(X[8:])
    torch.testing.assert_close(result.mean.squeeze(-1), native.mean)
    torch.testing.assert_close(result.variance.squeeze(-1), native.variance)
    assert result.samples.shape == (8, 2, 2, 1)


def test_factory_recursive_workflow_preserves_first_step():
    X = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    model = create_model("SingleTaskGP", X, X.sin()).eval()
    history = X[-3:]
    result = forecast(model, history, method="recursive", steps=2, response_lags=[0])
    native = model.posterior(history[-1:], observation_noise=True)
    torch.testing.assert_close(result.mean[:1], native.mean)
    torch.testing.assert_close(result.variance[:1], native.variance)
