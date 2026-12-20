"""Check optimization histories, multiobjective metrics and benchmark adapters."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

from robotorchan.benchmarks.comparative.visualization import BenchmarkPlot
from robotorchan.benchmarks.comparative.visualization import PlotSeries as BenchmarkSeries
from robotorchan.study.trial import Trial, TrialState
from robotorchan.visualization import (
    plot_optimization_history,
    plot_pareto_front,
    prepare_benchmark_data,
    prepare_hypervolume_data,
    prepare_optimization_history_data,
    prepare_pareto_front_data,
    prepare_regret_data,
    prepare_study_history_data,
)


def test_history_and_regret():
    values = torch.tensor([4.0, 3.0, 5.0, 2.0])
    feasible = torch.tensor([False, True, False, True])
    data = prepare_optimization_history_data(values, direction="minimize", feasible=feasible)
    assert data.series[-1].x == (2.0, 3.0, 4.0)
    assert data.series[-1].y == (3.0, 3.0, 2.0)
    regret = prepare_regret_data(values, direction="minimize", optimum=1.0, feasible=feasible)
    assert regret.series[0].y == (2.0, 2.0, 1.0)
    cumulative = prepare_regret_data(values, direction="minimize", optimum=1.0, kind="cumulative")
    assert cumulative.series[0].y == (3.0, 5.0, 9.0, 10.0)
    with pytest.raises(ValueError, match="requires feasible"):
        prepare_regret_data(
            values, direction="minimize", optimum=1.0, feasible=feasible, kind="cumulative"
        )
    with pytest.raises(ValueError, match="exceeds"):
        prepare_regret_data(values, direction="minimize", optimum=3.0)


def test_study_completed_scalar_snapshots():
    study = SimpleNamespace(
        trials=(
            Trial(0, {"x": 0.0}, TrialState.COMPLETE, 2.0),
            Trial(1, {"x": 0.5}, TrialState.RUNNING),
            Trial(2, {"x": 1.0}, TrialState.COMPLETE, 3.0),
        ),
        output_names=(),
    )
    data = prepare_study_history_data(study, direction="maximize")
    assert data.series[-1].x == (0.0, 2.0)
    assert data.series[-1].y == (2.0, 3.0)
    assert data.xlabel == "Trial number"


def test_pareto_and_hypervolume_mixed_directions():
    values = torch.tensor([[1.0, 4.0], [2.0, 3.0], [3.0, 5.0], [4.0, 1.0]])
    directions = ("maximize", "minimize")
    feasible = torch.tensor([True, True, True, False])
    data = prepare_pareto_front_data(values, directions=directions, feasible=feasible)
    assert data.series[0].x == (1.0,)
    assert data.series[1].x == (4.0,)
    assert data.series[2].x == (2.0, 3.0)
    reference = torch.tensor([0.0, 6.0])
    result = prepare_hypervolume_data(
        values, directions=directions, reference_point=reference, feasible=feasible
    )
    oriented = values * torch.tensor([1.0, -1.0])
    hv = Hypervolume(torch.tensor([0.0, -6.0]))
    expected = [hv.compute(oriented[:i][feasible[:i]]) for i in range(1, len(values) + 1)]
    assert result.series[0].y == pytest.approx(expected)


def test_full_dimensional_dominance():
    values = torch.tensor([[2.0, 2.0, 0.0], [1.0, 1.0, 3.0]])
    data = prepare_pareto_front_data(values, directions=("maximize",) * 3)
    assert data.series[0].name == "Pareto front"
    assert data.series[0].x == (2.0, 1.0)


def test_benchmark_nonfinite_segments():
    spec = BenchmarkPlot(
        "Comparison",
        "Evaluations",
        "Regret",
        (BenchmarkSeries("A", (1, 2, 3, 4), (float("inf"), 2, float("inf"), 1)),),
    )
    with pytest.raises(ValueError, match="finite"):
        prepare_benchmark_data(spec)
    data = prepare_benchmark_data(spec, nonfinite="omit")
    assert data.series[0].x == (2.0,)
    assert data.series[1].x == (4.0,)


def test_native_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    ax = plot_optimization_history(torch.tensor([1.0, 2.0]), direction="maximize")
    try:
        assert tuple(ax.lines[0].get_ydata()) == (1.0, 2.0)
    finally:
        plt.close(ax.figure)
    fig = plot_pareto_front(
        torch.tensor([[1.0, 2.0], [2.0, 1.0]]),
        directions=("maximize", "maximize"),
        backend="plotly",
    )
    assert fig.data[0].mode == "markers"
