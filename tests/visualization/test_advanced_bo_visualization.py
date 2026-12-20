"""Numerical and rendering checks for advanced Bayesian optimization plots."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from robotorchan.semantics.constraints import ContinuousConstraint
from robotorchan.study.trial import Trial, TrialState
from robotorchan.visualization import (
    plot_decoupled_mask,
    plot_fidelity,
    prepare_budget_data,
    prepare_cost_history_data,
    prepare_cost_performance_data,
    prepare_decoupled_mask_data,
    prepare_decoupled_observations_data,
    prepare_decoupled_study_data,
    prepare_fidelity_data,
    prepare_preference_comparisons_data,
    prepare_preference_probability_data,
    prepare_safety_data,
    prepare_transfer_weights_data,
)
from robotorchan.workflow.cost_budget import CostBudget


class _Model:
    training = False

    def posterior(self, X, observation_noise=False):
        mean = X.sum(-1, keepdim=True)
        return SimpleNamespace(mean=mean, variance=torch.full_like(mean, 0.01))


def test_fidelity_comparison():
    X = torch.tensor([[0.0, 1.0], [0.5, 1.0], [1.0, 1.0]])
    data = prepare_fidelity_data(_Model(), X, [0.0, 1.0], fidelity_dim=1)
    assert data.series[0].y == (0.0, 0.5, 1.0)
    assert data.series[1].y == (1.0, 1.5, 2.0)
    assert X[:, 1].tolist() == [1.0] * 3


def test_cost_and_budget():
    costs = torch.tensor([1.0, 2.0, 0.0])
    data = prepare_cost_history_data(costs, predicted_costs=torch.ones(3))
    assert data.series[0].y == (1.0, 3.0, 3.0)
    assert data.series[1].y == (1.0, 2.0, 3.0)
    performance = prepare_cost_performance_data(
        torch.tensor([4.0, 2.0, 3.0]), costs, direction="minimize"
    )
    assert performance.series[0].x == (1.0, 3.0, 3.0)
    assert performance.series[0].y == (4.0, 2.0, 2.0)
    budget = CostBudget(10, spent=2)
    budget.reserve("pending", 3)
    snapshot = prepare_budget_data([budget])
    assert [s.y for s in snapshot.series] == [(2.0,), (3.0,), (5.0,), (10.0,)]
    assert budget.reserved == 3


def test_native_safety_screen():
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    constraints = (ContinuousConstraint(0, 0.75),)
    data = prepare_safety_data(_Model(), bounds, constraints, resolution=3)
    assert data.z == ((1.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    margins = prepare_safety_data(_Model(), bounds, constraints, resolution=3, constraint_index=0)
    assert margins.z[0][0] == pytest.approx(0.55)


def test_preference_and_transfer():
    points = torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])
    data = prepare_preference_comparisons_data(points, torch.tensor([[1, 0], [2, 1]]))
    assert data.series[-2].x == (1.0, 3.0)
    assert data.series[-1].x == (0.0, 1.0)
    probability = prepare_preference_probability_data(torch.tensor([[0.5, 0.25], [0.75, 0.5]]))
    assert probability.z == ((0.5, 0.25), (0.75, 0.5))
    weights = prepare_transfer_weights_data(torch.tensor([[0.75, 0.25], [0.5, 0.5]]))
    assert weights.series[-1].name == "Target"
    assert weights.series[-1].y == (0.25, 0.5)
    with pytest.raises(ValueError, match="sum to one"):
        prepare_transfer_weights_data(torch.tensor([0.5, 0.25]))


def test_decoupled_masks_and_observations():
    selected = torch.tensor([[True, False], [True, True], [False, True]])
    observed = torch.tensor([[True, False], [False, True], [False, False]])
    failed = torch.tensor([[False, False], [False, False], [False, True]])
    data = prepare_decoupled_mask_data(selected, observed, failed=failed)
    assert data.z == ((2.0, 1.0, 0.0), (0.0, 2.0, 3.0))
    values = torch.tensor([[1.0, float("nan")], [float("nan"), 2.0], [0.0, 0.0]])
    outcomes = prepare_decoupled_observations_data(values, observed)
    assert outcomes.series[0].y == (1.0,)
    assert outcomes.series[1].y == (2.0,)
    assert outcomes.series[1].x == (2.0,)


def test_decoupled_study_snapshots():
    study = SimpleNamespace(
        output_names=("a", "b"),
        trials=(
            Trial(
                0,
                {"x": 0.0},
                TrialState.RUNNING,
                evaluation_mask=("a", "b"),
                observations={"a": 1.0},
            ),
            Trial(1, {"x": 1.0}, TrialState.FAIL, evaluation_mask=("b",)),
        ),
    )
    data = prepare_decoupled_study_data(study)
    assert data.z == ((2.0, 0.0), (1.0, 3.0))
    assert data.x == (0.0, 1.0)


def test_native_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    X = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    ax = plot_fidelity(_Model(), X, [0.0, 1.0], fidelity_dim=1)
    try:
        assert len(ax.lines) == 2
    finally:
        plt.close(ax.figure)
    selected = torch.tensor([[True, False], [True, True]])
    observed = torch.tensor([[True, False], [False, True]])
    fig = plot_decoupled_mask(selected, observed, backend="plotly")
    assert fig.data[0].type == "heatmap"
