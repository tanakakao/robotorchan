"""Adapters for existing renderer-independent benchmark results."""

from __future__ import annotations

from math import isfinite

from robotorchan.benchmarks.anytime_visualization import prepare_anytime_series
from robotorchan.benchmarks.comparative.visualization import BenchmarkPlot
from robotorchan.visualization._data import PlotData, PlotSeries
from robotorchan.visualization._render import render_plot


def prepare_benchmark_data(plot: BenchmarkPlot, *, nonfinite="raise"):
    """Adapt existing benchmark specifications without recomputing statistics.

    Nonfinite scores are rejected by default. With nonfinite="omit", split
    curves into contiguous finite segments rather than bridging missing
    checkpoints. No zero values or uncertainty bounds are invented.
    """
    if nonfinite not in ("raise", "omit"):
        raise ValueError("nonfinite must be raise or omit.")
    result = []
    for item in plot.series:
        if len(item.x) != len(item.y) or not item.x:
            raise ValueError("Benchmark coordinates must be aligned and nonempty.")
        if (item.lower is None) != (item.upper is None):
            raise ValueError("Both benchmark interval bounds are required.")
        if item.lower is not None and (
            len(item.lower) != len(item.x) or len(item.upper) != len(item.x)
        ):
            raise ValueError("Benchmark intervals must align with coordinates.")
        if not all(isfinite(x) for x in item.x):
            raise ValueError("Benchmark checkpoints must be finite.")
        if nonfinite == "raise":
            result.append(
                PlotSeries(item.name, item.x, item.y, lower=item.lower, upper=item.upper)
            )
            continue
        start = 0
        segment = 0
        while start < len(item.x):
            if not isfinite(item.y[start]):
                start += 1
                continue
            end = start + 1
            while end < len(item.x) and isfinite(item.y[end]):
                end += 1
            lower = None if item.lower is None else item.lower[start:end]
            upper = None if item.upper is None else item.upper[start:end]
            if lower is not None and not all(isfinite(v) for v in (*lower, *upper)):
                lower = upper = None
            name = item.name if segment == 0 else f"{item.name} (segment {segment + 1})"
            result.append(
                PlotSeries(
                    name,
                    item.x[start:end],
                    item.y[start:end],
                    kind="scatter" if end - start == 1 and lower is None else "line",
                    lower=lower,
                    upper=upper,
                )
            )
            segment += 1
            start = end
    if not result:
        raise ValueError("No finite benchmark observations are available.")
    return PlotData(tuple(result), plot.title, plot.x_label, plot.y_label)


def plot_benchmark(plot=None, *, data=None, nonfinite="raise", **kwargs):
    """Render existing comparative benchmark plot specifications."""
    if data is None:
        if plot is None:
            raise ValueError("Provide a benchmark specification or prepared data.")
        data = prepare_benchmark_data(plot, nonfinite=nonfinite)
    elif plot is not None or nonfinite != "raise":
        raise ValueError("Prepared data cannot be combined with benchmark inputs.")
    return render_plot(data, **kwargs)


def prepare_anytime_data(report):
    """Adapt the existing bootstrap confidence interval statistics."""
    return PlotData(
        tuple(
            PlotSeries(
                item.strategy,
                item.evaluations,
                item.mean,
                lower=item.ci_lower,
                upper=item.ci_upper,
            )
            for item in prepare_anytime_series(report)
        ),
        "Anytime performance",
        "Additional evaluations",
        report.metric.replace("_", " "),
    )


def plot_anytime(report=None, *, data=None, **kwargs):
    """Render a benchmark anytime report using either optional backend."""
    if data is None:
        if report is None:
            raise ValueError("Provide a report or prepared data.")
        data = prepare_anytime_data(report)
    elif report is not None:
        raise ValueError("Prepared data cannot be combined with a report.")
    return render_plot(data, **kwargs)
