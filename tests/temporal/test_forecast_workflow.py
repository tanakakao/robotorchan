"""Verify workflow forecasts preserve native prediction contracts."""

import pytest
import torch

from robotorchan.temporal.forecast import ForecastResult
from robotorchan.workflow import forecast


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
