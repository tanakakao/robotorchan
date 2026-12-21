"""Test reusable visualization data and optional native renderers."""

from __future__ import annotations

import json
import subprocess
import sys
from types import MappingProxyType

import pytest

from robotorchan.visualization import PlotData, PlotSeries, PlotStyle, render_plot


def _data():
    return PlotData(
        (
            PlotSeries(
                "mean",
                (0, 1),
                (2, 3),
                lower=(1, 2),
                upper=(3, 4),
                interval_label="95% credible interval",
            ),
            PlotSeries("observed", (0, 1), (2, 4), kind="scatter"),
        ),
        title="Prediction",
        xlabel="Temperature",
        ylabel="Strength",
    )


def test_data_is_portable_and_independent():
    data = _data()
    payload = json.loads(json.dumps(data.to_dict(), allow_nan=False))
    assert payload["series"][0]["lower"] == [1, 2]
    assert payload["series"][0]["interval_label"] == "95% credible interval"
    source = [1, 2]
    series = PlotSeries("line", source, (3, 4))
    source[0] = 9
    assert series.x == (1, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x": (0,), "y": (1, 2)},
        {"x": (0,), "y": (float("nan"),)},
        {"x": (0,), "y": (1,), "lower": (0,)},
        {"x": (0,), "y": (1,), "lower": (2,), "upper": (0,)},
        {"x": (1, 0), "y": (1, 2), "lower": (0, 1), "upper": (2, 3)},
        {"x": (0,), "y": (1,), "kind": "scatter", "lower": (0,), "upper": (2,)},
    ],
)
def test_invalid_data(kwargs):
    with pytest.raises(ValueError):
        PlotSeries("bad", **kwargs)


def test_invalid_options():
    with pytest.raises(ValueError, match="Unknown series"):
        render_plot(_data(), series_kwargs={"missing": {}})
    with pytest.raises(ValueError, match="backend"):
        render_plot(_data(), backend="unknown")
    with pytest.raises(ValueError, match="interval_alpha"):
        render_plot(_data(), interval_alpha=2)
    with pytest.raises(ValueError, match="accepts ax"):
        render_plot(_data(), fig=object())


def test_backend_imports_are_lazy():
    code = (
        "import sys; from robotorchan.visualization import PlotData, PlotSeries; "
        "assert 'matplotlib.pyplot' not in sys.modules; "
        "assert 'plotly.graph_objects' not in sys.modules; "
        "PlotData((PlotSeries('x', (0,), (1,)),))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match=r"robotorchan\[visualization\]"):
        render_plot(_data())
    monkeypatch.setitem(sys.modules, "plotly", None)
    monkeypatch.setitem(sys.modules, "plotly.graph_objects", None)
    with pytest.raises(ImportError, match="visualization-plotly"):
        render_plot(_data(), backend="plotly")


@pytest.mark.parametrize("style_factory", [PlotStyle, dict, lambda **kw: MappingProxyType(kw)])
def test_matplotlib_reusable_style_and_native_axes(tmp_path, style_factory):
    mpl = pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    data = _data()
    original = mpl.rcParams["font.size"]
    style = style_factory(figsize=(8, 5), font_size=14, line_width=2, grid=False)
    ax = render_plot(
        data,
        style=style,
        title="Report",
        series_kwargs={"mean": {"color": "navy", "linewidth": 3}},
        interval_kwargs={"mean": {"alpha": 0.4}},
    )
    try:
        assert ax.get_title() == "Report"
        assert ax.lines[0].get_color() == "navy"
        assert ax.lines[0].get_linewidth() == 3
        assert ax.collections[0].get_alpha() == 0.4
        assert tuple(ax.figure.get_size_inches()) == (8, 5)
        assert mpl.rcParams["font.size"] == original
        ax.set_ylabel("Edited")
        ax.figure.savefig(tmp_path / "report.svg")
        assert (tmp_path / "report.svg").stat().st_size > 0
        assert render_plot(data, ax=ax, style=style) is ax
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("style_factory", [PlotStyle, dict])
def test_plotly_reusable_style_and_native_figure(style_factory):
    go = pytest.importorskip("plotly.graph_objects")
    fig = go.Figure()
    style = style_factory(figsize=(8, 5), font_size=14, line_width=2, grid=False)
    result = render_plot(
        _data(),
        backend="plotly",
        fig=fig,
        style=style,
        title="Report",
        series_kwargs={"mean": {"line": {"color": "navy", "width": 3}}},
        interval_kwargs={"mean": {"opacity": 0.4}},
        backend_kwargs={"template": "plotly_white"},
    )
    assert result is fig
    assert fig.layout.title.text == "Report"
    assert fig.layout.width == 768
    assert fig.data[0].opacity == 0.4
    assert fig.data[1].line.color == "navy"
    assert fig.data[1].line.width == 3
    assert list(fig.data[1].y) == [2, 3]
    assert fig.data[2].mode == "markers"
    fig.update_layout(title_text="Edited")
    assert fig.layout.title.text == "Edited"


def test_mapping_validation():
    with pytest.raises(TypeError, match="grdi"):
        render_plot(_data(), style={"grdi": True})
    with pytest.raises(TypeError, match="style must be"):
        render_plot(_data(), style=[])
    with pytest.raises(ValueError, match="interval_alpha"):
        render_plot(_data(), style={"interval_alpha": 2})
