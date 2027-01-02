"""Observed, predicted and candidate objective-space visualization contracts."""

from statistics import NormalDist
from unittest.mock import patch

import pytest
import torch
from botorch.models import ModelListGP, SingleTaskGP
from botorch.utils.multi_objective.pareto import is_non_dominated

from robotorchan.visualization import (
    PlotSeries,
    plot_pareto_front,
    prepare_pareto_front_data,
)


def _series(data):
    return {item.name: item for item in data.series}


@pytest.mark.parametrize("model_list", [False, True])
def test_predictions_match_native_posterior(model_list):
    X = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    Y = torch.cat((X.sin(), X.square()), dim=-1)
    if model_list:
        model = ModelListGP(SingleTaskGP(X, Y[:, :1]), SingleTaskGP(X, Y[:, 1:])).eval()
    else:
        model = SingleTaskGP(X, Y).eval()
    pool = torch.linspace(0, 1, 17, dtype=X.dtype).unsqueeze(-1)
    candidates = X[[2, 5]]
    directions = ("maximize", "minimize")
    data = prepare_pareto_front_data(
        Y,
        directions=directions,
        model=model,
        candidates=candidates,
        prediction_X=pool,
        candidate_interval=0.95,
    )
    with torch.no_grad():
        prediction = model.posterior(pool).mean
        candidate = model.posterior(candidates)
    mask = is_non_dominated(prediction * prediction.new_tensor([1, -1]), deduplicate=False)
    front = _series(data)["Predicted Pareto front"]
    points = _series(data)["Candidates"]
    torch.testing.assert_close(torch.tensor(front.x, dtype=X.dtype), prediction[mask, 0])
    torch.testing.assert_close(torch.tensor(front.y, dtype=X.dtype), prediction[mask, 1])
    torch.testing.assert_close(torch.tensor(points.x, dtype=X.dtype), candidate.mean[:, 0])
    torch.testing.assert_close(torch.tensor(points.y, dtype=X.dtype), candidate.mean[:, 1])
    width = candidate.variance.sqrt() * NormalDist().inv_cdf(0.975)
    torch.testing.assert_close(torch.tensor(points.x_error, dtype=X.dtype), width[:, 0])
    torch.testing.assert_close(torch.tensor(points.y_error, dtype=X.dtype), width[:, 1])
    observed = prepare_pareto_front_data(Y, directions=directions)
    assert data.series[: len(observed.series)] == observed.series
    assert not model.training
    assert "x_error" not in observed.to_dict()["series"][0]
    assert "x_error" in data.to_dict()["series"][-1]


def test_separate_fronts_feasibility_and_full_dimension():
    observed = torch.tensor([[1.0, 1.0, 0.0], [2.0, 2.0, 1.0], [0.0, 0.0, 2.0], [9.0, 9.0, -9.0]])
    predicted = torch.tensor([[3.0, 3.0, 1.0], [4.0, 4.0, 2.0], [1.0, 1.0, 3.0], [8.0, 8.0, -8.0]])
    candidates = torch.tensor([[10.0, 10.0, -10.0]])
    mask = torch.tensor([True, True, True, False])
    data = prepare_pareto_front_data(
        observed,
        directions=("maximize", "maximize", "minimize"),
        feasible=mask,
        predicted_Y=predicted,
        predicted_feasible=mask,
        candidate_Y=candidates,
        show_predicted_points=True,
    )
    groups = _series(data)
    # Projection alone would remove first points; full-dimensional dominance retains them.
    assert groups["Pareto front"].x == (1.0, 2.0)
    assert groups["Predicted Pareto front"].x == (3.0, 4.0)
    assert groups["Predicted dominated"].x == (1.0,)
    assert groups["Predicted infeasible"].x == (8.0,)
    assert groups["Infeasible"].x == (9.0,)
    assert groups["Candidates"].x == (10.0,)
    predicted_only = prepare_pareto_front_data(
        predicted_Y=predicted,
        directions=("maximize", "maximize", "minimize"),
        predicted_feasible=mask,
    )
    assert list(_series(predicted_only)) == ["Predicted Pareto front"]


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_pairwise_candidate_intervals_and_prediction_reuse(backend):
    pytest.importorskip(backend)
    X = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    Y = torch.cat((X, X.square(), X.cos()), dim=-1)
    model = SingleTaskGP(X, Y).eval()
    with patch.object(model, "posterior", wraps=model.posterior) as posterior:
        result = plot_pareto_front(
            Y,
            directions=("maximize", "minimize", "maximize"),
            model=model,
            candidates=X[:2],
            prediction_X=X[2:],
            candidate_interval=0.9,
            layout="pairwise",
            backend=backend,
        )
        assert posterior.call_count == 2
    with torch.no_grad():
        candidate = model.posterior(X[:2])
    width = candidate.variance.sqrt() * NormalDist().inv_cdf(0.95)
    for panel, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        if backend == "matplotlib":
            ax = result[1].flat[panel]
            points = next(c for c in ax.collections if c.get_label() == "Candidates")
            torch.testing.assert_close(
                torch.tensor(points.get_offsets(), dtype=X.dtype), candidate.mean[:, [a, b]]
            )
            errorbar = ax.containers[-1]
            xbars, ybars = errorbar.lines[2]
            for segments, axis in ((xbars.get_segments(), a), (ybars.get_segments(), b)):
                coordinate = 0 if axis == a else 1
                actual = [abs(s[1][coordinate] - s[0][coordinate]) / 2 for s in segments]
                torch.testing.assert_close(torch.tensor(actual, dtype=X.dtype), width[:, axis])
        else:
            axis = "x" if panel == 0 else f"x{panel + 1}"
            points = next(t for t in result.data if t.name == "Candidates" and t.xaxis == axis)
            assert points.marker.symbol == "x"
            torch.testing.assert_close(
                torch.tensor(points.error_x.array, dtype=X.dtype), width[:, a]
            )
            torch.testing.assert_close(
                torch.tensor(points.error_y.array, dtype=X.dtype), width[:, b]
            )
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        plt.close(result[0])


@pytest.mark.parametrize(
    "options,match",
    [
        ({"candidates": torch.ones(1, 1)}, "model"),
        ({"prediction_X": torch.ones(1, 1)}, "model"),
        ({"candidates": torch.ones(1, 1), "candidate_Y": torch.ones(1, 2)}, "not both"),
        ({"prediction_X": torch.ones(1, 1), "predicted_Y": torch.ones(1, 2)}, "not both"),
        ({"candidate_Y": torch.ones(1, 3)}, "direction"),
        ({"candidate_Y": torch.tensor([[1.0, float("nan")]])}, "finite"),
        ({"candidate_Y": torch.ones(1, 2), "candidate_interval": 0.9}, "requires"),
        ({"candidate_interval": 1.0}, "between"),
        ({"predicted_feasible": [True]}, "prediction pool"),
        ({"predicted_Y": torch.ones(2, 2), "predicted_feasible": [True]}, "boolean vector"),
        ({"show_predicted_points": True}, "prediction pool"),
    ],
)
def test_invalid_inputs(options, match):
    with pytest.raises(ValueError, match=match):
        prepare_pareto_front_data(torch.ones(2, 2), directions=("maximize", "maximize"), **options)


def test_predicted_only_plot_and_prepared_redraw():
    plt = pytest.importorskip("matplotlib.pyplot")
    predicted = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    directions = ("maximize", "maximize")
    ax = plot_pareto_front(predicted_Y=predicted, directions=directions)
    assert ax.collections[0].get_label() == "Predicted Pareto front"
    plt.close(ax.figure)
    data = prepare_pareto_front_data(predicted_Y=predicted, directions=directions)
    ax = plot_pareto_front(data=data)
    assert ax.collections[0].get_label() == "Predicted Pareto front"
    plt.close(ax.figure)
    with pytest.raises(ValueError, match="Prepared data"):
        plot_pareto_front(data=data, candidate_Y=predicted)
    with pytest.raises(ValueError, match="No feasible"):
        prepare_pareto_front_data(
            predicted_Y=predicted, directions=directions, predicted_feasible=[False, False]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "line", "x_error": (1.0,)},
        {"kind": "scatter", "x_error": (-1.0,)},
        {"kind": "scatter", "y_error": (1.0, 2.0)},
    ],
)
def test_invalid_scatter_error_data(kwargs):
    with pytest.raises(ValueError, match="Scatter errors"):
        PlotSeries("invalid", (0.0,), (1.0,), **kwargs)
