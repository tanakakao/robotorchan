"""Numerical checks for GP visualization data and optional renderers."""

from __future__ import annotations

import pytest
import torch
from botorch.acquisition import PosteriorMean
from botorch.models import ModelListGP, SingleTaskGP
from gpytorch.kernels import RBFKernel

from robotorchan.models.standard.single_task import MixedSingleTaskGP
from robotorchan.models.standard.single_task import SingleTaskGP as RobotorchanSingleTaskGP
from robotorchan.visualization import (
    make_slice_grid,
    plot_acquisition,
    plot_posterior,
    plot_posterior_slices,
    prepare_acquisition_data,
    prepare_acquisition_surface_data,
    prepare_covariance_data,
    prepare_kernel_data,
    prepare_posterior_data,
    prepare_posterior_samples_data,
    prepare_prediction_surface_data,
    render_field,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_posterior_moments(dtype):
    X = torch.linspace(0, 1, 8, dtype=dtype).unsqueeze(-1)
    Y = X.sin()
    model = SingleTaskGP(X, Y).eval()
    with torch.no_grad():
        posterior = model.posterior(X)
    data = prepare_posterior_data(model, X.flip(0), train_X=X, train_Y=Y)
    mean = torch.tensor(data.series[0].y, dtype=dtype)
    torch.testing.assert_close(mean, posterior.mean[:, 0])
    lower = torch.tensor(data.series[0].lower, dtype=dtype)
    torch.testing.assert_close(
        lower, posterior.mean[:, 0] - 1.959963984540054 * posterior.variance[:, 0].sqrt()
    )
    assert data.series[1].kind == "scatter"
    assert not model.training
    samples = prepare_posterior_samples_data(model, X, num_samples=3)
    assert len(samples.series) == 3
    cov = prepare_covariance_data(model, X)
    torch.testing.assert_close(
        torch.tensor(cov.z, dtype=dtype), posterior.distribution.covariance_matrix
    )


def test_field_matches_native_predictions():
    X = torch.rand(8, 2, dtype=torch.double)
    model = SingleTaskGP(X, X.sum(-1, keepdim=True)).eval()
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=X.dtype)
    data = prepare_prediction_surface_data(model, bounds, resolution=4)
    xx, yy = torch.meshgrid(
        torch.tensor(data.x, dtype=X.dtype),
        torch.tensor(data.y, dtype=X.dtype),
        indexing="xy",
    )
    points = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
    with torch.no_grad():
        expected = model.posterior(points).mean.reshape(4, 4)
    torch.testing.assert_close(torch.tensor(data.z, dtype=X.dtype), expected)
    with pytest.raises(ValueError, match="fixed"):
        prepare_posterior_data(model, X)


def test_kernel_matches_native():
    X = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
    kernel = RBFKernel().double()
    data = prepare_kernel_data(kernel, X)
    torch.testing.assert_close(torch.tensor(data.z, dtype=X.dtype), kernel(X).to_dense())


def test_native_renderers():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly.graph_objects")
    import matplotlib.pyplot as plt

    X = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(X, X.sin()).eval()
    prepared = prepare_posterior_data(model, X)
    ax = plot_posterior(data=prepared, mean_kwargs={"color": "navy"})
    try:
        assert ax.lines[0].get_color() == "navy"
    finally:
        plt.close(ax.figure)
    data = prepare_kernel_data(RBFKernel().double(), X)
    for kind in ("heatmap", "contour", "surface"):
        ax = render_field(data, kind=kind, field_kwargs={"cmap": "viridis"})
        plt.close(ax.figure)
        fig = render_field(data, kind=kind, backend="plotly")
        assert fig.data[0].type == kind


def _automatic_model():
    X = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]], dtype=torch.double)
    model = RobotorchanSingleTaskGP(X, X.sum(-1, keepdim=True)).eval()
    return model, X


def test_automatic_grid_and_posterior():
    model, X = _automatic_model()
    grid = make_slice_grid(model, dimension=0, step=0.25, fixed_features={1: 0.5})
    assert grid.shape == (5, 3)
    torch.testing.assert_close(grid[:, 0], torch.linspace(0, 1, 5, dtype=X.dtype))
    torch.testing.assert_close(grid[:, 1:], torch.full((5, 2), 0.5, dtype=X.dtype))
    data = prepare_posterior_data(
        model, dimension=0, step=0.25, candidates=X[1:2], point_mode="projection"
    )
    assert [series.name for series in data.series] == ["Mean", "Observations", "Candidates"]
    assert len(data.series[1].x) == 3
    with pytest.raises(ValueError):
        make_slice_grid(model, step=0.1, resolution=10)


def test_automatic_surface_matches_explicit():
    model, X = _automatic_model()
    automatic = prepare_prediction_surface_data(
        model, dimensions=(0, 1), reference=X[1], resolution=4
    )
    explicit = prepare_prediction_surface_data(
        model, torch.stack((X[0], X[-1])), fixed_values=X[1], resolution=4
    )
    torch.testing.assert_close(torch.tensor(automatic.z), torch.tensor(explicit.z))


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_automatic_slice_panels(backend):
    pytest.importorskip(backend)
    model, X = _automatic_model()
    result = plot_posterior_slices(
        model, reference=X[1], dimensions=[0, 2], resolution=5, backend=backend
    )
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        fig, axes = result
        try:
            assert axes.shape == (1, 2)
            assert all(ax.lines for ax in axes.flat)
        finally:
            plt.close(fig)
    else:
        assert any(trace.xaxis == "x2" for trace in result.data)


def test_automatic_acquisition_matches_explicit():
    model, X = _automatic_model()
    acquisition = PosteriorMean(model)
    grid = make_slice_grid(model, dimension=0, reference=X[1], resolution=5)
    automatic = prepare_acquisition_data(acquisition, reference=X[1], resolution=5)
    explicit = prepare_acquisition_data(acquisition, grid)
    assert automatic.series[0].x == explicit.series[0].x
    torch.testing.assert_close(
        torch.tensor(automatic.series[0].y), torch.tensor(explicit.series[0].y)
    )
    surface = prepare_acquisition_surface_data(
        acquisition, reference=X[1], resolution=4, candidates=X[1:2], show_observations=True
    )
    explicit_surface = prepare_acquisition_surface_data(
        acquisition, torch.stack((X[0], X[-1])), fixed_values=X[1], resolution=4
    )
    torch.testing.assert_close(torch.tensor(surface.z), torch.tensor(explicit_surface.z))
    assert [point.name for point in surface.points] == ["Observations", "Candidates"]


def test_mixed_grid_preserves_categories():
    X = torch.tensor([[0.0, 0.0], [0.5, 2.0], [1.0, 2.0]], dtype=torch.double)
    model = MixedSingleTaskGP(X, X[:, :1], cat_dims=[1]).eval()
    grid = make_slice_grid(model, dimension=0, reference="mean", resolution=5)
    assert torch.all(grid[:, 1] == 2)
    categorical = make_slice_grid(model, dimension=1)
    torch.testing.assert_close(categorical[:, 1], X[:, 1].unique(sorted=True))
    with pytest.raises(ValueError):
        make_slice_grid(model, dimension=0, fixed_features={1: 1.0})


def test_multioutput_automatic_observations():
    X = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
    Y = torch.cat((X.sin(), X.cos()), dim=-1)
    model = RobotorchanSingleTaskGP(X, Y).eval()
    data = prepare_posterior_data(model, output_index=1, resolution=5)
    observations = next(series for series in data.series if series.name == "Observations")
    torch.testing.assert_close(torch.tensor(observations.y, dtype=Y.dtype), Y[:, 1])


def test_model_list_uses_selected_training_coordinates():
    first, X = _automatic_model()
    second_X = X * 0.5
    second_Y = second_X.sum(-1, keepdim=True)
    second = RobotorchanSingleTaskGP(second_X, second_Y).eval()
    model = ModelListGP(first, second).eval()
    data = prepare_posterior_data(
        model, output_index=1, resolution=5, point_mode="projection", interval=None
    )
    assert data.series[0].x[-1] == 0.5
    assert data.series[1].x == tuple(second_X[:, 0].tolist())
    assert data.series[1].y == tuple(second_Y[:, 0].tolist())
    surface = prepare_prediction_surface_data(
        model, output_index=1, resolution=4, show_observations=True, point_mode="projection"
    )
    assert surface.x[-1] == 0.5
    assert surface.points[0].x == tuple(second_X[:, 0].tolist())


def test_mixed_panels_accept_continuous_resolution():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    X = torch.tensor([[0.0, 0.0], [0.5, 2.0], [1.0, 2.0]], dtype=torch.double)
    model = MixedSingleTaskGP(X, X[:, :1], cat_dims=[1]).eval()
    fig, axes = plot_posterior_slices(model, resolution=5)
    try:
        assert len(axes[0, 0].lines[0].get_xdata()) == 5
        assert list(axes[0, 1].lines[0].get_xdata()) == [0.0, 2.0]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("direction, expected", [("maximize", 0.0), ("minimize", 1.0)])
def test_best_reference_selects_requested_output(direction, expected):
    X = torch.tensor([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]], dtype=torch.double)
    Y = torch.stack((X[:, 0], -X[:, 0]), dim=-1)
    model = RobotorchanSingleTaskGP(X, Y).eval()
    grid = make_slice_grid(
        model, reference="best", output_index=1, direction=direction, resolution=5
    )
    assert torch.all(grid[:, 1] == expected)
    data = prepare_posterior_data(
        model, reference="best", output_index=1, direction=direction, resolution=5
    )
    assert f"x1={expected:g}" in data.title


def test_model_list_best_reference():
    first, X = _automatic_model()
    second = RobotorchanSingleTaskGP(X, -X[:, :1]).eval()
    model = ModelListGP(first, second).eval()
    grid = make_slice_grid(model, reference="best", output_index=1, resolution=5)
    assert torch.all(grid[:, 1:] == 0)


def test_slice_tolerance_is_absolute():
    X = torch.tensor([[0.0, 1000.0], [0.5, 1000.005], [1.0, 1000.0]], dtype=torch.double)
    model = RobotorchanSingleTaskGP(X, X[:, :1]).eval()
    grid = make_slice_grid(model, fixed_features={1: 1000.0}, resolution=5)
    strict = prepare_posterior_data(model, grid)
    near = prepare_posterior_data(model, grid, point_mode="near_slice", slice_atol=0.01)
    assert len(strict.series[1].x) == 2
    assert len(near.series[1].x) == 3


@pytest.mark.parametrize("mode, count", [("slice", 1), ("near_slice", 3), ("projection", 3)])
def test_acquisition_marker_modes(mode, count):
    model, X = _automatic_model()
    acquisition = PosteriorMean(model)
    data = prepare_acquisition_data(
        acquisition,
        reference=X[1],
        resolution=5,
        show_observations=True,
        candidates=X,
        point_mode=mode,
        slice_atol=0.5,
    )
    assert [series.name for series in data.series] == ["Acquisition", "Observations", "Candidates"]
    assert len(data.series[1].x) == count
    assert len(data.series[2].x) == count
    if mode == "projection":
        with torch.no_grad():
            expected = acquisition(X.unsqueeze(-2))
        torch.testing.assert_close(torch.tensor(data.series[2].y, dtype=X.dtype), expected)


def test_acquisition_marker_legacy_strict_validation():
    model, X = _automatic_model()
    with pytest.raises(ValueError, match="Markers must lie"):
        prepare_acquisition_data(PosteriorMean(model), reference=X[1], candidates=X)


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
@pytest.mark.parametrize("acquisition", [False, True])
def test_grouped_mixed_slice_matches_native(backend, acquisition):
    pytest.importorskip(backend)
    X = torch.tensor([[0.0, 0.0], [0.5, 2.0], [1.0, 2.0]], dtype=torch.double)
    model = MixedSingleTaskGP(X, X[:, :1], cat_dims=[1]).eval()
    if acquisition:
        result = plot_acquisition(PosteriorMean(model), group_by=1, resolution=5, backend=backend)
    else:
        result = plot_posterior(
            model, group_by=1, resolution=5, backend=backend, show_observations=False
        )
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        try:
            curves = [(line.get_label(), line.get_ydata()) for line in result.lines]
        finally:
            plt.close(result.figure)
    else:
        curves = [(trace.name, trace.y) for trace in result.data if trace.fill != "toself"]
    assert [name for name, _ in curves] == ["x1=0", "x1=2"]
    for level, (_, values) in zip((0, 2), curves, strict=True):
        grid = make_slice_grid(model, resolution=5, fixed_features={1: level})
        with torch.no_grad():
            expected = model.posterior(grid).mean.squeeze(-1)
        torch.testing.assert_close(torch.tensor(values, dtype=X.dtype), expected)


def test_grouped_slice_validation():
    model, _ = _automatic_model()
    with pytest.raises(ValueError, match="group_values"):
        plot_posterior(model, group_by=1)
    with pytest.raises(ValueError, match="group dimensions"):
        plot_posterior(model, group_by=0)
    with pytest.raises(ValueError, match="group_by"):
        plot_acquisition(PosteriorMean(model), group_values=[0.5])


def test_grouped_continuous_multiple_dimensions():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    model, _ = _automatic_model()
    ax = plot_posterior(
        model,
        group_by=[1, 2],
        group_values=[(0.0, 0.5), (1.0, 0.5)],
        resolution=5,
        show_observations=False,
    )
    try:
        assert [line.get_label() for line in ax.lines] == ["x1=0, x2=0.5", "x1=1, x2=0.5"]
        for line, level in zip(ax.lines, (0.0, 1.0), strict=True):
            grid = make_slice_grid(model, resolution=5, fixed_features={1: level, 2: 0.5})
            with torch.no_grad():
                expected = model.posterior(grid).mean.squeeze(-1)
            torch.testing.assert_close(torch.tensor(line.get_ydata(), dtype=grid.dtype), expected)
    finally:
        plt.close(ax.figure)


def test_grouped_acquisition_marker_colors():
    pytest.importorskip("plotly")
    X = torch.tensor([[0.0, 0.0], [0.5, 2.0], [1.0, 2.0]], dtype=torch.double)
    model = MixedSingleTaskGP(X, X[:, :1], cat_dims=[1]).eval()
    fig = plot_acquisition(
        PosteriorMean(model), group_by=1, show_observations=True, backend="plotly"
    )
    traces = {trace.name: trace for trace in fig.data}
    for label in ("x1=0", "x1=2"):
        curve = traces[label]
        points = traces[f"{label}: Observations"]
        assert curve.line.color == points.marker.color
        assert curve.legendgroup == points.legendgroup == label


@pytest.mark.parametrize(
    "values, message",
    [
        ([float("nan")], "finite"),
        ([float("inf")], "finite"),
        ([(0.0, 1.0)], "match group dimensions"),
        ([0.5, 0.5], "distinct groups"),
        (list(range(51)), "distinct groups"),
    ],
)
def test_grouped_invalid_values(values, message):
    model, _ = _automatic_model()
    with pytest.raises(ValueError, match=message):
        plot_posterior(model, group_by=1, group_values=values)
    with pytest.raises(ValueError, match=message):
        plot_acquisition(PosteriorMean(model), group_by=1, group_values=values)


def test_grouped_close_values_have_distinct_labels():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    model, _ = _automatic_model()
    ax = plot_posterior(
        model, group_by=1, group_values=[0.50000001, 0.50000002], show_observations=False
    )
    try:
        assert [line.get_label() for line in ax.lines] == ["x1=0.50000001", "x1=0.50000002"]
    finally:
        plt.close(ax.figure)


def test_grouped_panels_and_intervals():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    model, _ = _automatic_model()
    fig, axes = plot_posterior_slices(
        model, group_by=2, group_values=[0.0, 1.0], resolution=5, show_observations=False
    )
    try:
        assert axes.shape == (1, 2)
        for dimension, ax in enumerate(axes.flat):
            assert [line.get_label() for line in ax.lines] == ["x2=0", "x2=1"]
            assert len(ax.collections) == 2
            for level, band in zip((0.0, 1.0), ax.collections, strict=True):
                data = prepare_posterior_data(
                    model, dimension=dimension, fixed_features={2: level}, resolution=5
                )
                vertices = torch.tensor(band.get_paths()[0].vertices[:, 1])
                expected = torch.tensor(data.series[0].lower + data.series[0].upper)
                torch.testing.assert_close(vertices.min(), expected.min().to(vertices.dtype))
                torch.testing.assert_close(vertices.max(), expected.max().to(vertices.dtype))
    finally:
        plt.close(fig)
