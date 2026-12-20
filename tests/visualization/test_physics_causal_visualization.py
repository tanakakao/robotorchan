"""Checks for physical, causal and assimilation visualization contracts."""

from types import SimpleNamespace

import pytest
import torch

from robotorchan.causal.graph import CausalGraph
from robotorchan.visualization import (
    plot_causal_graph,
    prepare_assimilation_data,
    prepare_assimilation_uncertainty_data,
    prepare_calibration_trace_data,
    prepare_causal_graph_data,
    prepare_identifiability_data,
    prepare_intervention_effect_data,
    prepare_parameter_posterior_data,
    prepare_physics_prediction_data,
    prepare_physics_residual_data,
)


def test_physics_prediction_and_residual():
    physical = torch.tensor([1.0, 2.0, 3.0])
    corrected = physical + 1
    observed = torch.tensor([2.0, float("nan"), 5.0])
    data = prepare_physics_prediction_data(
        [0, 1, 2], physical, corrected, observed=observed
    )
    assert data.series[-1].x == (0.0, 2.0)
    residual = prepare_physics_residual_data(
        [0, 1, 2], physical, observed, corrected=corrected
    )
    assert residual.series[1].y == (1.0, 2.0)
    assert residual.series[2].y == (0.0, 1.0)


def test_calibration_samples_and_identifiability():
    samples = torch.tensor([[[1.0], [3.0]], [[2.0], [4.0]]])
    trace = prepare_calibration_trace_data(samples)
    assert trace.series[0].y == (1.0, 3.0)
    assert trace.series[1].y == (2.0, 4.0)
    posterior = prepare_parameter_posterior_data(samples)
    assert posterior.series[0].x == (1.0, 2.0, 3.0, 4.0)
    assert posterior.series[0].y == (0.25, 0.5, 0.75, 1.0)
    result = SimpleNamespace(singular_values=torch.tensor([3.0, 0.0]), rank=1)
    assert prepare_identifiability_data(result).series[0].y == (3.0, 0.0)


def test_causal_layout_and_intervention_quantiles():
    graph = CausalGraph.from_edges([("A", "B"), ("B", "C")], nodes=["A", "B", "C", "D"])
    data = prepare_causal_graph_data(graph)
    assert data["edges"] == (("A", "B"), ("B", "C"))
    assert set(data["positions"]) == {"A", "B", "C", "D"}
    assert data["positions"]["A"][0] < data["positions"]["B"][0]
    samples = torch.tensor([[0.0, 2.0], [2.0, 4.0]])
    effect = prepare_intervention_effect_data([0, 1], samples, interval=0.5)
    assert effect.series[0].y == (1.0, 3.0)
    assert effect.series[0].lower == (0.5, 2.5)


def test_assimilation_signed_reduction():
    result = SimpleNamespace(
        predicted_mean=torch.tensor([[0.0], [1.0]]),
        filtered_mean=torch.tensor([[1.0], [2.0]]),
        predicted_covariance=torch.tensor([[[2.0]], [[1.0]]]),
        filtered_covariance=torch.tensor([[[1.0]], [[2.0]]]),
    )
    data = prepare_assimilation_data(result, [0, 1], interval=0.95)
    assert data.series[1].y == (1.0, 2.0)
    uncertainty = prepare_assimilation_uncertainty_data(result, [0, 1])
    assert uncertainty.series[-1].y == (1.0, -1.0)


def test_graph_native_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    graph = CausalGraph.from_edges([("A", "B")])
    ax = plot_causal_graph(graph)
    try:
        assert len(ax.texts) == 3
    finally:
        plt.close(ax.figure)
    fig = plot_causal_graph(graph, backend="plotly")
    assert len(fig.layout.annotations) == 1
