"""Read saved case-study artifacts and plot budget curves."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from matplotlib.axes import Axes

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap


def published_tables(
    folder: Path, case: str
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the manifest and the selected case's summary, curve and paired tables."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if case not in manifest.get("cases", manifest.get("settings", {})):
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


def published_pairs(contrasts: pd.DataFrame, finals: dict[str, dict[int, float]]) -> pd.DataFrame:
    """Recompute archived paired gaps and verify their point estimates and intervals."""
    rows = []
    for pair in contrasts.itertuples(index=False):
        left, right = finals[pair.method], finals[pair.reference]
        seeds = sorted(left.keys() & right.keys())
        saved_count = pair.seed_pairs if hasattr(pair, "seed_pairs") else pair.pairs
        if len(seeds) != saved_count:
            raise ValueError("Number of paired seeds differs from the saved comparison.")
        lhs, rhs = [
            {seed: torch.tensor([values[seed]], dtype=torch.double) for seed in seeds}
            for values in (left, right)
        ]
        interval = compare_paired_bootstrap(lhs, rhs, n_resamples=10_000).difference
        values = [interval.mean.item(), interval.lower.item(), interval.upper.item()]
        saved = [pair.mean_difference, pair.ci95_lower, pair.ci95_upper]
        torch.testing.assert_close(
            torch.tensor(values, dtype=torch.double),
            torch.tensor(saved, dtype=torch.double),
            rtol=0,
            atol=1e-10,
        )
        rows.append((pair.method, pair.reference, len(seeds), *values))
    return pd.DataFrame(
        rows, columns=["method", "reference", "seeds", "mean difference", "95% lower", "95% upper"]
    )
