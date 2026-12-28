"""Render paired campaign results without training any models."""

import argparse
import json
from pathlib import Path
from statistics import mean

from robotorchan.visualization import PlotData, PlotSeries, render_plot


def prepare(report, nodes):
    """Use complete seed pairs, with one point per added full evaluation."""
    records = [r for r in report["records"] if r["nodes"] == nodes]
    if not records or any("failure" in r for r in records):
        raise ValueError("Select a complete grid without failures.")
    plots = []
    for case, metric, title, unit in [
        ("inverse", "trace", "Spectrum inversion", "Best integrated loss"),
        ("pareto", "trace", "Feasible Pareto set", "Hypervolume"),
        ("learning", "imse", "Active learning", "Integrated MSE"),
        ("fidelity", "regret", "Fine-grid regret", "Simple regret"),
        ("analytic", "rmse", "Profile regression", "RMSE"),
        ("vibration", "peak_hz", "Vibration prediction", "Peak error [Hz]"),
    ]:
        rows = [r for r in records if r["case"] == case]
        if not rows:
            continue
        seeds = {r["seed"] for r in rows}
        series = []
        for method in sorted({r["method"] for r in rows}):
            group = [r for r in rows if r["method"] == method]
            if {r["seed"] for r in group} != seeds or len(group) != len(seeds):
                raise ValueError("Unpaired seeds.")
            if metric == "trace":
                values = [mean(step) for step in zip(*(r[metric] for r in group), strict=True)]
                axis = "Additional evaluations"
                series.append(PlotSeries(method, range(len(values)), values))
            else:
                cost = case == "learning"
                axis = "Additional cost" if cost else "Wall time [s]"
                series.append(
                    PlotSeries(
                        method,
                        [r["cost" if cost else "seconds"] for r in group],
                        [r[metric] for r in group],
                        "scatter",
                    )
                )
        plots.append(PlotData(series, f"{title} ({nodes} nodes, {len(seeds)} seeds)", axis, unit))
    return plots


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--nodes", type=int, default=33)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panels = prepare(json.loads(args.input.read_text(encoding="utf-8")), args.nodes)
    if not panels:
        parser.error("No supported cases found")
    fig, axes = plt.subplots(
        (len(panels) + 1) // 2,
        2,
        squeeze=False,
        figsize=(13, 4 * ((len(panels) + 1) // 2)),
        layout="constrained",
    )
    for i, ax in enumerate(axes.flat):
        if i < len(panels):
            render_plot(panels[i], ax=ax)
        else:
            ax.remove()
    fig.savefig(args.output)
