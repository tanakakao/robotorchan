"""Numerical tests for temporal visualization using native result contracts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from robotorchan.temporal.classification.forecast import ClassificationForecastResult
from robotorchan.temporal.decomposition import AdditiveComponentPosterior
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory
from robotorchan.temporal.forecast import ForecastResult
from robotorchan.temporal.forecasting.metrics import evaluate_forecast
from robotorchan.visualization import (
    plot_dynamic_regret,
    plot_forecast,
    prepare_classification_forecast_data,
    prepare_decomposition_data,
    prepare_dynamic_history_data,
    prepare_dynamic_regret_data,
    prepare_evaluation_timeline_data,
    prepare_forecast_data,
    prepare_forecast_metrics_data,
)


def test_forecast_preserves_joint_draws_and_quantiles():
    mean = torch.tensor([[1.0], [2.0], [3.0]])
    samples = torch.stack((mean - 1, mean + 1))
    result = ForecastResult(mean, torch.ones_like(mean), samples)
    data = prepare_forecast_data(
        result,
        torch.arange(3),
        interval=0.5,
        trajectories=2,
        observed=torch.tensor([[1.0], [float("nan")], [4.0]]),
    )
    assert data.series[0].y == (0.0, 1.0, 2.0)
    assert data.series[1].y == (2.0, 3.0, 4.0)
    assert data.series[2].lower == (0.5, 1.5, 2.5)
    assert data.series[2].upper == (1.5, 2.5, 3.5)
    assert data.series[3].x == (0.0, 2.0)


def test_forecast_channel_and_class_probabilities():
    result = ForecastResult(torch.ones(3, 2), torch.ones(3, 2))
    with pytest.raises(ValueError, match="Specify channel"):
        prepare_forecast_data(result, torch.arange(3))
    data = prepare_forecast_data(
        result, torch.arange(3), channel=1, interval=0.9, interval_method="gaussian"
    )
    assert data.series[0].y == (1.0, 1.0, 1.0)
    classification = ClassificationForecastResult(torch.tensor([[0.25, 0.75], [0.5, 0.5]]))
    data = prepare_classification_forecast_data(classification, torch.arange(2))
    assert data.series[1].y == (0.75, 0.5)


def test_forecast_metrics_keep_missing_horizon_gap():
    mean = torch.zeros(1, 3, 1)
    result = ForecastResult(mean, torch.ones_like(mean))
    targets = torch.tensor([[[1.0], [float("nan")], [3.0]]])
    metrics = evaluate_forecast(result, targets)
    data = prepare_forecast_metrics_data(metrics)
    assert data.series[0].x == (1.0,)
    assert data.series[0].y == (1.0,)
    assert data.series[1].x == (3.0,)
    assert data.series[1].y == (3.0,)


def test_decomposition_total_band_includes_cross_covariance():
    mean = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    covariance = torch.eye(4)
    covariance[0, 2] = covariance[2, 0] = 0.5
    covariance[1, 3] = covariance[3, 1] = 0.5
    result = AdditiveComponentPosterior(mean, covariance.reshape(2, 2, 2, 2), torch.ones(2))
    data = prepare_decomposition_data(result, torch.arange(2), interval=0.95)
    assert data.series[-1].y == (5.0, 7.0)
    width = data.series[-1].upper[0] - 5.0
    assert width == pytest.approx(1.959964 * 3**0.5)


def test_dynamic_regret_and_clocks():
    data = prepare_dynamic_regret_data(torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0]))
    assert data.series[0].y == (1.0, 2.0)
    assert data.series[1].y == (1.0, 3.0)
    result = SimpleNamespace(
        decision_times=torch.tensor([0.0, 1.0]),
        target_times=torch.tensor([1.0, 2.0]),
        available_times=torch.tensor([3.0, 2.0]),
        training_counts=torch.tensor([2, 3]),
        candidates=torch.tensor([[[1.0, 0.5]], [[2.0, 0.7]]]),
        outcomes=torch.tensor([[[3.0]], [[4.0]]]),
    )
    assert prepare_dynamic_history_data(result).series[0].x == (0.0, 1.0)
    assert prepare_dynamic_history_data(
        result, statistic="candidate", dimension=1
    ).series[0].x == (1.0, 2.0)
    assert prepare_dynamic_history_data(result, statistic="outcome").series[0].x == (3.0, 2.0)


def test_timeline_hides_future_availability():
    X = torch.tensor([[1.0], [3.0]])
    history = TemporalEvaluationHistory(
        X=X,
        Y=torch.tensor([[1.0, 2.0], [3.0, float("nan")]]),
        mask=torch.tensor([[True, True], [True, False]]),
        start_times=torch.tensor([0.0, 2.0]),
        end_times=X[:, 0],
        arrival_times=torch.tensor([[1.0, 4.0], [5.0, float("nan")]]),
        costs=torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
    )
    data = prepare_evaluation_timeline_data(history, decision_time=2.5)
    assert data.series[0].x == (0.0, 0.0, 2.0)
    assert data.series[1].x == (1.0, 1.0)
    assert data.series[2].x == (1.0,)


def test_native_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    result = ForecastResult(torch.ones(2, 1), torch.ones(2, 1))
    ax = plot_forecast(result, torch.arange(2))
    try:
        assert tuple(ax.lines[0].get_ydata()) == (1.0, 1.0)
    finally:
        plt.close(ax.figure)
    fig = plot_dynamic_regret(
        torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0]), backend="plotly"
    )
    assert len(fig.data) == 2
