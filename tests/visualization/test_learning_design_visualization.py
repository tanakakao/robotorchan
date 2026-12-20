"""Numerical checks for active learning and Bayesian design visualization."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from robotorchan.acquisition.active_learning.parameter_design import (
    gaussian_parameter_information_gain,
    gaussian_parameter_posterior_covariance,
    qGaussianParameterInformationGain,
)
from robotorchan.visualization import (
    plot_design_covariance,
    plot_learning_curve,
    prepare_design_covariance_data,
    prepare_design_scores_data,
    prepare_integrated_uncertainty_data,
    prepare_learning_curve_data,
    prepare_parameter_information_data,
    prepare_parameter_uncertainty_data,
    prepare_pool_scores_data,
    prepare_uncertainty_reduction_data,
)


class _VarianceModel:
    training = False

    def __init__(self, factor):
        self.factor = factor

    def posterior(self, X, observation_noise=False):
        variance = X[..., :1] * self.factor + self.factor
        return SimpleNamespace(variance=variance)


def test_learning_curve_and_quantiles():
    scores = {"AL": torch.tensor([[4.0, 2.0], [2.0, 0.0]])}
    data = prepare_learning_curve_data(scores, evaluations=(5, 10), interval=0.5)
    assert data.series[0].x == (5.0, 10.0)
    assert data.series[0].y == (3.0, 1.0)
    assert data.series[0].lower == (2.5, 0.5)
    assert data.series[0].upper == (3.5, 1.5)
    with pytest.raises(ValueError, match="share checkpoints"):
        prepare_learning_curve_data({"A": torch.ones(2), "B": torch.ones(3)})


def test_pool_ranking_preserves_selected_indices():
    data = prepare_pool_scores_data(torch.tensor([2.0, 5.0, 5.0, 1.0]), selected_indices=[0, 2])
    assert data.series[0].y == (5.0, 5.0, 2.0, 1.0)
    assert data.series[1].x == (2.0, 3.0)
    assert data.series[1].y == (5.0, 2.0)


def test_uncertainty_reduction_and_reference_average():
    X = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    before, after = _VarianceModel(2), _VarianceModel(1)
    data = prepare_uncertainty_reduction_data(before, after, X)
    assert data.series[-1].y == (1.0, 2.0)
    increase = prepare_uncertainty_reduction_data(after, before, X)
    assert increase.series[-1].y == (-1.0, -2.0)
    history = prepare_integrated_uncertainty_data(
        (before, after), X, weights=torch.tensor([1.0, 3.0])
    )
    assert history.series[0].y == (3.5, 1.75)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gaussian_design_native_metrics(dtype):
    prior = torch.eye(2, dtype=dtype)
    noise = torch.eye(2, dtype=dtype)
    sensitivity = torch.stack((prior, prior * 2))
    expected = gaussian_parameter_information_gain(sensitivity, prior, noise)
    data = prepare_parameter_information_data(sensitivity, prior, noise)
    torch.testing.assert_close(torch.tensor(data.series[0].y, dtype=dtype), expected)
    posterior = gaussian_parameter_posterior_covariance(sensitivity[0], prior, noise)
    uncertainty = prepare_parameter_uncertainty_data(sensitivity[0], prior, noise)
    torch.testing.assert_close(
        torch.tensor(uncertainty.series[1].y, dtype=dtype), posterior.diagonal()
    )
    covariance = prepare_design_covariance_data(sensitivity[0], prior, noise)
    torch.testing.assert_close(torch.tensor(covariance.z, dtype=dtype), posterior)


def test_joint_native_design_scores():
    prior = torch.eye(2, dtype=torch.double)
    designs = torch.stack((prior, prior * 2))
    acquisition = qGaussianParameterInformationGain(
        prior,
        lambda X: X,
        lambda X: prior.expand(*X.shape[:-2], 2, 2),
    )
    data = prepare_design_scores_data(acquisition, designs)
    torch.testing.assert_close(
        torch.tensor(data.series[0].y, dtype=prior.dtype), acquisition(designs)
    )
    assert "q=2" in data.title


def test_native_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    ax = plot_learning_curve({"AL": torch.tensor([3.0, 2.0])})
    try:
        assert tuple(ax.lines[0].get_ydata()) == (3.0, 2.0)
    finally:
        plt.close(ax.figure)
    prior = torch.eye(2)
    fig = plot_design_covariance(prior, prior, prior, backend="plotly")
    assert fig.data[0].type == "heatmap"
