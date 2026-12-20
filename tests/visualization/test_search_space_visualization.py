"""Numerical checks for mixed slices, constraints and trust regions."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.visualization import (
    plot_feasibility,
    plot_trust_region,
    prepare_feasibility_data,
    prepare_mixed_slice_data,
    prepare_partial_dependence_data,
    prepare_probability_of_feasibility_data,
    prepare_trust_region_data,
)


class _SliceModel:
    training = False

    def posterior(self, X, observation_noise=False):
        return SimpleNamespace(mean=X.sum(-1, keepdim=True), variance=torch.ones_like(X[..., :1]))


def test_mixed_slice_legal_categories_and_integers():
    bounds = torch.tensor([[0.0, 0.0, 0.0], [1.0, 4.0, 9.0]])
    space = MixedVariableSpace(bounds, integer_dims=(1,), categorical_values={2: [9, 0, 4]})
    data = prepare_mixed_slice_data(
        _SliceModel(),
        bounds,
        dimension=2,
        fixed_features={0: 0.5, 1: 2},
        variable_space=space,
    )
    assert data.series[0].x == (9.0, 0.0, 4.0)
    assert data.series[0].y == (11.5, 2.5, 6.5)
    assert data.series[0].kind == "scatter"
    integer = prepare_mixed_slice_data(
        _SliceModel(),
        bounds,
        dimension=1,
        fixed_features={0: 0.5, 2: 4},
        variable_space=space,
    )
    assert integer.series[0].x == (0.0, 1.0, 2.0, 3.0, 4.0)
    with pytest.raises(ValueError, match="categorical"):
        prepare_mixed_slice_data(
            _SliceModel(),
            bounds,
            dimension=1,
            fixed_features={0: 0.5, 2: 5},
            variable_space=space,
        )


def test_partial_dependence_and_ice():
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    reference = torch.tensor([[0.0, 0.25], [1.0, 0.75]])
    data = prepare_partial_dependence_data(_SliceModel(), bounds, reference, resolution=3, ice=True)
    assert data.series[0].y == (0.5, 1.0, 1.5)
    assert data.series[1].y == (0.25, 0.75, 1.25)
    assert data.series[2].y == (0.75, 1.25, 1.75)
    torch.testing.assert_close(reference, torch.tensor([[0.0, 0.25], [1.0, 0.75]]))


def test_candidate_constraints():
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    linear = (torch.tensor([0, 1]), torch.tensor([1.0, 1.0]), 1.0)
    data = prepare_feasibility_data(bounds, inequality_constraints=(linear,), resolution=3)
    assert data.z == ((0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    constraints = CandidateConstraints(
        nonlinear_inequality_constraints=((lambda x: x[0] - 0.5, True),)
    )
    violation = prepare_feasibility_data(
        bounds, constraints=constraints, resolution=3, statistic="violation"
    )
    assert violation.z == ((0.5, 0.0, 0.0),) * 3


def test_probability_surface_and_validation():
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    data = prepare_probability_of_feasibility_data(lambda X: X[..., 0], bounds, resolution=3)
    assert data.z == ((0.0, 0.5, 1.0),) * 3
    with pytest.raises(ValueError, match="probabilities"):
        prepare_probability_of_feasibility_data(lambda X: X[..., 0] + 2, bounds, resolution=3)


def test_region_projection():
    regions = torch.tensor([[[0.0, 0.2], [0.5, 0.8]], [[0.5, 0.0], [1.0, 0.5]]])
    data = prepare_trust_region_data(regions, candidates=torch.tensor([[0.25, 0.5]]))
    assert data.series[0].x == (0.0, 0.5, 0.5, 0.0, 0.0)
    assert data.series[2].kind == "scatter"


def test_native_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    ax = plot_trust_region(bounds)
    try:
        assert len(ax.lines) == 1
    finally:
        plt.close(ax.figure)
    fig = plot_feasibility(bounds, resolution=3, backend="plotly")
    assert fig.data[0].type == "heatmap"
