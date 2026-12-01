"""Read saved case-study artifacts and plot budget curves."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes


def published_tables(
    folder: Path, case: str
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the manifest and the selected case's summary, curve and paired tables."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if case not in manifest["cases"]:
        raise ValueError(f"Unknown published case: {case}")
    summary, curves, paired = (
        pd.read_csv(folder / name).loc[lambda table: table["case"].eq(case)]
        for name in ("summary.csv", "curves.csv", "paired.csv")
    )
    return manifest, summary, curves, paired


def plot_budget_curve(
    ax: Axes, curves: pd.DataFrame, metric: str, ylabel: str, labels: dict[str, str]
) -> None:
    """Plot one curve per method, with an optional interquartile band."""
    for method, group in curves.groupby("method", sort=False):
        group = group.sort_values("evaluations")
        budget = group["evaluations"].to_numpy()
        (line,) = ax.plot(budget, group[metric].to_numpy(), "o-", label=labels.get(method, method))
        if {"p25", "p75"} <= set(group):
            ax.fill_between(
                budget,
                group["p25"].to_numpy(),
                group["p75"].to_numpy(),
                color=line.get_color(),
                alpha=0.12,
            )
    ax.set(xlabel="Evaluations", ylabel=ylabel)
    ax.legend()
