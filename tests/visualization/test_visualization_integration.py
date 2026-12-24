"""Integration checks for public visualization and report customization."""

from pathlib import Path

import pytest

import robotorchan.visualization as viz


def test_public_plot_catalog_covers_exports():
    guide = Path(__file__).resolve().parents[2] / "docs" / "guide" / "visualization.md"
    text = guide.read_text(encoding="utf-8")
    names = [name for name in viz.__all__ if name.startswith("plot_")]
    assert len(names) == len(set(names))
    for name in names:
        assert callable(getattr(viz, name))
        assert f"`{name}`" in text
        preparation_name = {
            "plot_candidates": "prepare_candidate_data",
            "plot_ordinal_probability": "prepare_class_probability_data",
            "plot_reliability_diagram": "prepare_reliability_data",
            "plot_posterior_slices": "prepare_posterior_data",
            "plot_uncertainty": "prepare_prediction_surface_data",
        }.get(name, f"prepare_{name[5:]}_data")
        assert callable(getattr(viz, preparation_name))


def _prepared():
    return viz.PlotData(
        (
            viz.PlotSeries("Mean", (0, 1), (2, 3), lower=(1, 2), upper=(3, 4)),
            viz.PlotSeries("Observed", (0, 1), (2, 4), kind="scatter"),
        ),
        title="Original",
    )


def test_matplotlib_report_native_aliases():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    data = _prepared()
    before = data.to_dict()
    ax = viz.render_plot(
        data,
        style=viz.PlotStyle(line_width=2),
        series_kwargs={"Mean": {"lw": 4}},
        interval_kwargs={"Mean": {"facecolor": "red"}},
        title="Report",
    )
    try:
        assert ax.lines[0].get_linewidth() == 4
        assert ax.get_title() == "Report"
        assert data.to_dict() == before
    finally:
        plt.close(ax.figure)


def test_plotly_report_native_aliases():
    pytest.importorskip("plotly.graph_objects")
    data = _prepared()
    before = data.to_dict()
    fig = viz.render_plot(
        data,
        backend="plotly",
        style=viz.PlotStyle(line_width=2, marker_size=5),
        series_kwargs={
            "Mean": {"line_color": "red", "line_width": 4},
            "Observed": {"marker_color": "green", "marker_size": 8},
        },
    )
    assert fig.data[0].fillcolor == "red"
    assert fig.data[1].line.color == "red"
    assert fig.data[1].line.width == 4
    assert fig.data[2].marker.color == "green"
    assert fig.data[2].marker.size == 8
    assert data.to_dict() == before


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
@pytest.mark.parametrize("kind", ["line", "field", "dag"])
@pytest.mark.parametrize("style_factory", [dict, viz.PlotStyle])
def test_shared_style_forms(backend, kind, style_factory):
    pytest.importorskip(backend)
    style = style_factory(figsize=(8, 4), title="Original", grid=True)
    if kind == "line":
        result = viz.plot_posterior(data=_prepared(), backend=backend, style=style, title="New")
    elif kind == "field":
        data = viz.FieldPlotData((0, 1), (0, 1), ((0, 1), (2, 3)))
        result = viz.render_field(data, backend=backend, style=style, title="New")
    else:
        data = {"positions": {"A": (0, 0), "B": (1, 0)}, "edges": (("A", "B"),)}
        result = viz.plot_causal_graph(data=data, backend=backend, style=style, title="New")
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        try:
            assert result.get_title() == "New"
            assert tuple(result.figure.get_size_inches()) == (8, 4)
        finally:
            plt.close(result.figure)
    else:
        assert result.layout.title.text == "New"
        assert result.layout.width == 768
        assert result.layout.height == 384
    if isinstance(style, dict):
        assert style == {"figsize": (8, 4), "title": "Original", "grid": True}
    else:
        assert style.title == "Original"


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
@pytest.mark.parametrize("kind", ["heatmap", "contour", "surface"])
def test_field_point_overlays(backend, kind):
    pytest.importorskip(backend)
    data = viz.FieldPlotData(
        (0, 1),
        (0, 1),
        ((0, 1), (2, 3)),
        points=(viz.PlotSeries("Candidates", (0.5,), (0.5,), kind="scatter"),),
    )
    result = viz.render_field(data, backend=backend, kind=kind, colorbar=False)
    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        try:
            assert result.collections[-1].get_label() == "Candidates"
        finally:
            plt.close(result.figure)
    else:
        assert result.data[-1].name == "Candidates"
        if kind == "surface":
            assert tuple(result.data[-1].z) == (1.5,)
