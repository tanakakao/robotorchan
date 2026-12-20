"""Numerical and native-renderer checks for Phase 4 diagnostic plots."""

from __future__ import annotations

import pytest
import torch
from botorch.models import SingleTaskGP

from robotorchan.visualization import (
    plot_confusion_matrix,
    plot_predicted_vs_actual,
    prepare_calibration_data,
    prepare_class_probability_data,
    prepare_classification_uncertainty_data,
    prepare_confusion_matrix_data,
    prepare_decision_boundary_data,
    prepare_predicted_vs_actual_data,
    prepare_regression_predictions,
    prepare_reliability_data,
    prepare_residuals_data,
)


class _Classifier:
    class_labels = (0, 1, 2)

    def predict_proba(self, X):
        p = X[:, 0]
        return torch.stack((1 - p, p * 0.25, p * 0.75), -1)


def test_regression_diagnostics():
    actual = torch.tensor([1.0, 3.0, 2.0])
    predicted = torch.tensor([2.0, 2.0, 2.0])
    parity = prepare_predicted_vs_actual_data(actual, predicted)
    assert parity.series[1].x == (1.0, 3.0, 2.0)
    assert prepare_residuals_data(actual, predicted).series[1].y == (-1.0, 1.0, 0.0)
    coverage = prepare_calibration_data(
        actual,
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        torch.tensor([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]]),
        torch.tensor([0.5, 0.95]),
    )
    assert coverage.series[1].y == pytest.approx((1 / 3, 1.0))
    with pytest.raises(ValueError, match="aligned"):
        prepare_residuals_data(actual, predicted[:1])


def test_native_regression():
    X = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    Y = X.sin()
    model = SingleTaskGP(X, Y).eval()
    actual, predicted = prepare_regression_predictions(model, X, Y)
    torch.testing.assert_close(actual, Y[:, 0])
    torch.testing.assert_close(predicted, model.posterior(X).mean[:, 0])
    assert not model.training


def test_class_probabilities_and_ordinal():
    X = torch.linspace(0, 1, 5).unsqueeze(-1)
    model = _Classifier()
    data = prepare_class_probability_data(model, X)
    assert data.series[2].y == pytest.approx(tuple(model.predict_proba(X)[:, 2].tolist()))
    ordinal = prepare_class_probability_data(model, X, cumulative=True)
    assert ordinal.series[1].y == pytest.approx(
        tuple(model.predict_proba(X).cumsum(-1)[:, 1].tolist())
    )
    entropy = prepare_classification_uncertainty_data(model, X)
    assert entropy.series[0].y[0] == 0.0
    assert all(v >= 0 for v in entropy.series[0].y)


def test_reliability_and_confusion():
    probabilities = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.6, 0.4]])
    targets = torch.tensor([0, 0, 1, 1])
    data = prepare_reliability_data(probabilities, targets, n_bins=2)
    assert data.series[1].x == pytest.approx((0.75,))
    assert data.series[1].y == (0.5,)
    matrix = prepare_confusion_matrix_data(probabilities, targets)
    assert matrix.z == ((1.0, 1.0), (1.0, 1.0))
    normalized = prepare_confusion_matrix_data(probabilities, targets, normalize=True)
    assert normalized.z == ((0.5, 0.5), (0.5, 0.5))
    with pytest.raises(ValueError, match="invalid|Invalid"):
        prepare_confusion_matrix_data(probabilities, torch.tensor([0, 1, 2, 0]))


def test_decision_regions():
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    data = prepare_decision_boundary_data(_Classifier(), bounds, resolution=3)
    assert data.z == ((0.0, 0.0, 2.0),) * 3
    field = prepare_decision_boundary_data(
        _Classifier(), bounds, resolution=3, class_index=2
    )
    assert field.z[0] == (0.0, 0.375, 0.75)


def test_diagnostic_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    actual = torch.tensor([1.0, 2.0])
    ax = plot_predicted_vs_actual(actual, actual, title="Report")
    try:
        assert ax.get_title() == "Report"
    finally:
        plt.close(ax.figure)
    fig = plot_confusion_matrix(
        torch.tensor([[0.9, 0.1], [0.2, 0.8]]),
        torch.tensor([0, 1]),
        backend="plotly",
    )
    assert fig.data[0].type == "heatmap"
