"""Verify workflow forecasts preserve native prediction contracts."""

import pytest
import torch

from robotorchan.temporal.forecast import ForecastResult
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
