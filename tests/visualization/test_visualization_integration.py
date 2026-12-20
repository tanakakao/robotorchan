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
