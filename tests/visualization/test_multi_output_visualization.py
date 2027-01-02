"""Regression tests for multi-output plotting on native posterior models."""

import pytest
import torch
from botorch.models import ModelListGP, SingleTaskGP

from robotorchan.models import SingleTaskGP as RawGP
from robotorchan.visualization import (
    plot_posterior,
    plot_posterior_samples,
    plot_posterior_slices,
    plot_prediction_surface,
    plot_uncertainty,
    prepare_posterior_data,
    prepare_prediction_surface_data,
)


@pytest.fixture
def multi_model():
    X = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    Y = torch.cat((X.sin(), 4 + X.cos()), dim=-1)
    return RawGP(X, Y).eval(), X, Y


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
@pytest.mark.parametrize("model_list", [False, True])
def test_multiple_posterior_panels_match_native(multi_model, backend, model_list):
    pytest.importorskip(backend)
    model, X, Y = multi_model
    if model_list:
        model = ModelListGP(RawGP(X, Y[:, :1]), RawGP(X, Y[:, 1:])).eval()
    result = plot_posterior(
        model,
        output_index=[1, 0],
        output_names=["Cost", "Quality"],
        candidates=X[1:3],
        x_range=(0, 1),
        resolution=7,
        columns=1,
        figsize=(6, 8),
        backend=backend,
    )
    for panel, index in enumerate([1, 0]):
        expected = prepare_posterior_data(
            model, output_index=index, candidates=X[1:3], x_range=(0, 1), resolution=7
        )
        mean, observed, candidates = expected.series
        if backend == "matplotlib":
            fig, axes = result
            assert axes.shape == (2, 1)
            assert tuple(fig.get_size_inches()) == (6, 8)
            ax = axes[panel, 0]
            assert ax.get_ylabel() == ["Cost", "Quality"][panel]
            actual = ax.lines[0].get_ydata()
            torch.testing.assert_close(
                torch.tensor(ax.collections[1].get_offsets()[:, 1]),
                torch.tensor(observed.y, dtype=torch.double),
            )
            torch.testing.assert_close(
                torch.tensor(ax.collections[2].get_offsets()[:, 1]),
                torch.tensor(candidates.y, dtype=torch.double),
            )
        else:
            axis = "x" if panel == 0 else "x2"
            traces = [t for t in result.data if t.xaxis == axis]
            assert result.layout.width == 576
            actual = next(t.y for t in traces if t.name == "Mean")
            interval = next(t for t in traces if t.fill == "toself")
            assert tuple(interval.y) == (*mean.upper, *reversed(mean.lower))
            assert tuple(next(t.y for t in traces if t.name == "Observations")) == observed.y
            assert tuple(next(t.y for t in traces if t.name == "Candidates")) == candidates.y
        torch.testing.assert_close(
            torch.as_tensor(actual, dtype=torch.double), torch.tensor(mean.y, dtype=torch.double)
        )
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        plt.close(result[0])


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_overlay_and_grouped_slices(backend):
    pytest.importorskip(backend)
    X = torch.tensor(
        [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0]], dtype=torch.double
    )
    Y = torch.stack((X.sum(-1), X[:, 0] - X[:, 1]), dim=-1)
    model = RawGP(X, Y).eval()
    options = dict(
        output_index="all",
        group_by=1,
        group_values=[0.0, 1.0],
        resolution=5,
        interval=None,
        show_observations=False,
        backend=backend,
    )
    overlay = plot_posterior(model, layout="overlay", **options)
    panels = plot_posterior_slices(model, **options)
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        assert panels[1].shape == (1, 2)
        lines = overlay.lines
        labels = [line.get_label() for line in lines]
        values = [line.get_ydata() for line in lines]
        assert lines[0].get_linestyle() != lines[2].get_linestyle()
        plt.close(overlay.figure)
        plt.close(panels[0])
    else:
        labels = [t.name for t in overlay.data]
        values = [t.y for t in overlay.data]
        assert overlay.data[0].line.dash != overlay.data[2].line.dash
        assert {t.xaxis for t in panels.data} == {"x", "x2"}
    for k, (index, level) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        assert labels[k] == f"Output {index}: x1={level}"
        expected = prepare_posterior_data(
            model, output_index=index, fixed_features={1: level}, resolution=5, interval=None
        )
        torch.testing.assert_close(
            torch.as_tensor(values[k], dtype=torch.double),
            torch.tensor(expected.series[0].y, dtype=torch.double),
        )


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_joint_sample_paths_and_surfaces(backend, multi_model):
    pytest.importorskip(backend)
    model, X, _ = multi_model
    with torch.no_grad():
        torch.manual_seed(123)
        expected = model.posterior(X).rsample(torch.Size([3]))
    torch.manual_seed(123)
    result = plot_posterior_samples(model, X, output_index="all", num_samples=3, backend=backend)
    for index in range(2):
        if backend == "matplotlib":
            values = [line.get_ydata() for line in result[1][0, index].lines]
        else:
            values = [t.y for t in result.data if t.xaxis == ("x" if index == 0 else "x2")]
        torch.testing.assert_close(torch.tensor(values, dtype=torch.double), expected[:, :, index])
    X = torch.rand(8, 2, dtype=torch.double)
    model = SingleTaskGP(X, torch.stack((X.sum(-1), X.prod(-1)), dim=-1)).eval()
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    for fn, statistic in [(plot_prediction_surface, "mean"), (plot_uncertainty, "std")]:
        for kind in ["heatmap", "surface"]:
            surface = fn(
                model,
                bounds,
                output_index="all",
                resolution=4,
                backend=backend,
                kind=kind,
                colorbar=False,
            )
            for index in range(2):
                expected = prepare_prediction_surface_data(
                    model, bounds, output_index=index, resolution=4, statistic=statistic
                )
                if backend == "matplotlib":
                    ax = surface[1][0, index]
                    assert ax.get_title().startswith(f"Output {index}:")
                    if kind == "heatmap":
                        actual = ax.collections[0].get_array().reshape(4, 4)
                    else:
                        continue
                else:
                    actual = surface.data[index].z
                torch.testing.assert_close(
                    torch.as_tensor(actual, dtype=torch.double),
                    torch.tensor(expected.z, dtype=torch.double),
                )
            if backend == "matplotlib":
                import matplotlib.pyplot as plt

                plt.close(surface[0])
    if backend == "matplotlib":
        plt.close(result[0])


@pytest.mark.parametrize(
    "options",
    [
        {"output_index": []},
        {"output_index": [0, 0]},
        {"output_index": [2]},
        {"output_index": "unknown"},
        {"output_index": [True]},
        {"output_index": "all", "output_names": ["Only one"]},
        {"output_index": "all", "output_names": ["Same", "Same"]},
        {"output_index": "all", "columns": 0},
        {"output_index": "all", "layout": "invalid"},
    ],
)
def test_invalid_output_selection(multi_model, options):
    model, X, _ = multi_model
    with pytest.raises(ValueError):
        plot_posterior(model, X, **options)


def test_single_output_return_and_unused_axes(multi_model):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    model, X, _ = multi_model
    ax = plot_posterior(model, X, output_index=1)
    assert ax.get_ylabel() == "Response"
    plt.close(ax.figure)
    model = RawGP(X, torch.cat((X, X.square(), X.sin()), dim=-1)).eval()
    fig, axes = plot_posterior(model, X, output_index="all", columns=2)
    assert axes.shape == (2, 2)
    assert not axes[1, 1].get_visible()
    plt.close(fig)


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_pareto_pairwise_uses_all_objectives(backend):
    pytest.importorskip(backend)
    from robotorchan.visualization import plot_pareto_front

    # First point is dominated in projection (0, 1), but not across all three objectives.
    values = torch.tensor([[1.0, 1.0, 0.0], [2.0, 2.0, 1.0], [0.0, 0.0, 2.0]], dtype=torch.double)
    result = plot_pareto_front(
        values,
        directions=["maximize", "maximize", "minimize"],
        objective_names=["A", "B", "C"],
        layout="pairwise",
        columns=2,
        backend=backend,
    )
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        fig, axes = result
        assert axes.shape == (2, 2)
        assert not axes[1, 1].get_visible()
        points = next(c for c in axes[0, 0].collections if c.get_label() == "Pareto front")
        assert len(points.get_offsets()) == 2
        plt.close(fig)
    else:
        assert {t.xaxis for t in result.data} == {"x", "x2", "x3"}
        points = next(t for t in result.data if t.xaxis == "x" and t.name == "Pareto front")
        assert list(points.x) == [1.0, 2.0]
