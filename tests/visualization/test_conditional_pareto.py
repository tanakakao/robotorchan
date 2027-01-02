"""Conditional predicted Pareto fronts and finite domain generation."""

from types import SimpleNamespace

import pytest
import torch
from botorch.models import ModelListGP, SingleTaskGP

from robotorchan.models import MixedSingleTaskGP
from robotorchan.models import SingleTaskGP as RawGP
from robotorchan.visualization import plot_pareto_front, prepare_pareto_front_data
from robotorchan.visualization._pareto_domain import _conditional_pools


class _Model:
    """Analytic posterior means with a categorical performance offset."""

    training = False
    cat_dims = (1,)

    def __init__(self):
        self.raw_train_X = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.double)
        self.points = []

    def posterior(self, X, observation_noise=False):
        self.points.append(X.clone())
        return SimpleNamespace(mean=torch.stack((X[:, 0], 1 - X[:, 0] + X[:, 1]), -1))


DIRECTIONS = ("maximize", "maximize")


def _series(data):
    return {item.name: item for item in data.series}


def test_grouped_categories_independent_fronts():
    model = _Model()
    prepared = prepare_pareto_front_data(
        directions=DIRECTIONS, model=model, show_predicted_front=True, group_by=1, resolution=5
    )
    groups = _series(prepared)
    assert set(groups) == {"Predicted Pareto front (x1=0)", "Predicted Pareto front (x1=2)"}
    for level in (0, 2):
        group = groups[f"Predicted Pareto front (x1={level})"]
        assert group.x == (0.0, 0.25, 0.5, 0.75, 1.0)
        assert group.y == tuple(1 - x + level for x in group.x)
    assert len(model.points) == 2
    assert all(
        set(X[:, 1].tolist()) == {level} for X, level in zip(model.points, (0, 2), strict=True)
    )


def test_fixed_restricted_bounds_and_constraints():
    model = _Model()
    observed = torch.tensor([[10.0, 10.0]])
    data = prepare_pareto_front_data(
        observed,
        directions=DIRECTIONS,
        model=model,
        bounds=torch.tensor([[0.0, 0.0], [1.0, 2.0]]),
        fixed_features={1: 2.0},
        resolution=5,
        input_constraint=lambda X: X[:, 0] >= 0.25,
        output_constraint=lambda Y: Y[:, 0] <= 0.75,
        show_predicted_points=True,
    )
    groups = _series(data)
    assert groups["Pareto front"].x == (10.0,)
    assert groups["Predicted Pareto front"].x == (0.25, 0.5, 0.75)
    assert groups["Predicted infeasible"].x == (1.0,)
    assert torch.all(model.points[0][:, 1] == 2.0)
    assert torch.all(model.points[0][:, 0] >= 0.25)


def test_sobol_reproducible_and_categorical_levels():
    model = _Model()
    kwargs = dict(
        bounds=None,
        fixed_features=None,
        group_by=None,
        group_values=None,
        sampling="sobol",
        resolution=50,
        num_samples=9,
        seed=17,
    )
    ((_, X),) = _conditional_pools(model, **kwargs)
    ((_, repeat),) = _conditional_pools(model, **kwargs)
    assert torch.equal(X, repeat)
    assert X.shape == (9, 2)
    assert set(X[:, 1].tolist()) == {0.0, 2.0}
    assert torch.all((X[:, 0] >= 0) & (X[:, 0] <= 1))


def test_continuous_group_values_and_auto_sobol():
    model = _Model()
    options = dict(
        bounds=None,
        fixed_features={1: 0.0},
        group_by=0,
        group_values=[0.2, 0.9],
        sampling="auto",
        resolution=100,
        num_samples=32,
        seed=0,
    )
    groups = list(_conditional_pools(model, **options))
    assert [label for label, _ in groups] == ["x0=0.2", "x0=0.9"]
    assert [X[:, 0].item() for _, X in groups] == [0.2, 0.9]
    high = SimpleNamespace(raw_train_X=torch.stack((torch.zeros(4), torch.ones(4))))
    ((_, X),) = _conditional_pools(
        high, **{**options, "fixed_features": None, "group_by": None, "group_values": None}
    )
    assert X.shape == (32, 4)


@pytest.mark.parametrize("model_list", [False, True])
def test_native_posterior_matches_explicit_grid(model_list):
    X = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    Y = torch.cat((X, 1 - X), -1)
    model = (
        ModelListGP(RawGP(X, Y[:, :1]), RawGP(X, Y[:, 1:])) if model_list else RawGP(X, Y)
    ).eval()
    data = prepare_pareto_front_data(
        model=model, directions=DIRECTIONS, show_predicted_front=True, resolution=11
    )
    explicit = prepare_pareto_front_data(
        model=model,
        directions=DIRECTIONS,
        prediction_X=torch.linspace(0, 1, 11, dtype=X.dtype).unsqueeze(-1),
    )
    assert data == explicit


def test_native_model_explicit_bounds():
    X = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(X, torch.cat((X, 1 - X), -1)).eval()
    data = prepare_pareto_front_data(
        directions=DIRECTIONS, model=model, bounds=[[0.1], [0.9]], resolution=7
    )
    assert _series(data)["Predicted Pareto front"].x


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_front_styles_and_candidates(backend):
    pytest.importorskip(backend)
    model = _Model()
    observed = torch.tensor([[0.8, 0.2], [0.2, 0.8]])
    result = plot_pareto_front(
        observed,
        directions=DIRECTIONS,
        model=model,
        fixed_features={1: 0.0},
        candidates=torch.tensor([[0.5, 2.0]], dtype=torch.double),
        resolution=9,
        observed_front_style="step",
        backend=backend,
    )
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        line = next(line for line in result.lines if line.get_label() == "Predicted Pareto front")
        assert line.get_linestyle() == "--"
        assert list(line.get_xdata()) == sorted(line.get_xdata())
        obs = next(line for line in result.lines if line.get_label() == "Pareto front")
        assert len(obs.get_xdata()) == 3
        assert any(c.get_label() == "Candidates" for c in result.collections)
        plt.close(result.figure)
    else:
        line = next(t for t in result.data if t.name == "Predicted Pareto front")
        assert line.line.dash == "dash"
        assert list(line.x) == sorted(line.x)
        obs = next(t for t in result.data if t.name == "Pareto front")
        assert len(obs.x) == 3
        assert next(t for t in result.data if t.name == "Candidates").mode == "markers"


@pytest.mark.parametrize(
    "options,match",
    [
        ({"fixed_features": {1: 1.0}}, "categorical"),
        ({"fixed_features": {0: 2.0}}, "bounds"),
        ({"group_by": 0}, "group_values"),
        ({"group_by": 1, "fixed_features": {1: 0.0}}, "conflict"),
        ({"prediction_X": torch.ones(1, 2), "bounds": [[0, 0], [1, 2]]}, "explicit"),
        (
            {"input_constraint": lambda X: torch.zeros(len(X), dtype=torch.bool)},
            "No prediction inputs",
        ),
        ({"output_constraint": lambda Y: torch.ones(len(Y))}, "boolean vector"),
        ({"output_constraint": lambda Y: None}, "boolean vector"),
        ({"predicted_feasible": [True]}, "automatic pools"),
        ({"sampling": "invalid"}, "sampling"),
    ],
)
def test_invalid_conditions(options, match):
    with pytest.raises(ValueError, match=match):
        prepare_pareto_front_data(
            directions=DIRECTIONS, model=_Model(), show_predicted_front=True, **options
        )


def test_real_mixed_model_grouping():
    X = torch.tensor(
        [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 2.0], [0.5, 2.0], [1.0, 2.0]], dtype=torch.double
    )
    Y = torch.stack((X[:, 0], 1 - X[:, 0] + X[:, 1]), -1)
    model = MixedSingleTaskGP(X, Y, cat_dims=[1]).eval()
    data = prepare_pareto_front_data(directions=DIRECTIONS, model=model, group_by=1, resolution=8)
    for level in (0, 2):
        query = torch.stack(
            (torch.linspace(0, 1, 8, dtype=X.dtype), torch.full((8,), level, dtype=X.dtype)), -1
        )
        expected = prepare_pareto_front_data(directions=DIRECTIONS, model=model, prediction_X=query)
        group = _series(data)[f"Predicted Pareto front (x1={level})"]
        reference = _series(expected)["Predicted Pareto front"]
        assert group.x == reference.x
        assert group.y == reference.y


def test_infeasible_conditional_front_is_reported():
    model = _Model()
    observed = torch.tensor([[1.0, 1.0]])
    with pytest.warns(UserWarning, match="x1=0"):
        data = prepare_pareto_front_data(
            observed,
            directions=DIRECTIONS,
            model=model,
            group_by=1,
            output_constraint=lambda Y: Y[:, 1] > 1.5,
            resolution=5,
        )
    assert "Predicted Pareto front (x1=0)" not in _series(data)
    assert "Predicted Pareto front (x1=2)" in _series(data)
