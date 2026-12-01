"""Plot training time and peak resident memory across training-set sizes."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = [(48, "n48"), (96, "reference"), (192, "n192")]
METHODS = {
    "robotorchan_gp": ("robotorchan GP", "#126963", "o"),
    "botorch_gp": ("BoTorch GP", "#48648d", "D"),
    "sklearn_logistic": ("Logistic Regression", "#775472", "D"),
    "sklearn_rf": ("Random Forest", "#906116", "s"),
}


def plot(reports, output):
    results = {}
    for size, profile in SIZES:
        with (reports / profile / "summary.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["split"] == "in_domain":
                    key = size, row["task"], row["method"], row["metric"]
                    results[key] = [float(row[field]) for field in ("p25", "median", "p75")]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), layout="constrained")
    x = [n for n, _ in SIZES]
    for index, (task, title) in enumerate(
        (("regression", "Regression"), ("multiclass", "Multiclass classification"))
    ):
        for column, (metric, ylabel) in enumerate(
            (("fit_seconds", "Fit wall time (s)"), ("fit_peak_rss_mib", "Peak process RSS (MiB)"))
        ):
            ax = axes[index, column]
            for method, (name, color, marker) in METHODS.items():
                keys = [(n, task, method, metric) for n in x]
                if not all(key in results for key in keys):
                    continue
                p25, medians, p75 = zip(*(results[key] for key in keys), strict=True)
                ax.plot(x, medians, color=color, marker=marker, label=name)
                ax.fill_between(x, p25, p75, color=color, alpha=0.13)
            if column == 0:
                ax.set_yscale("log")
            ax.set_xscale("log", base=2)
            ax.set_xticks(x, [str(n) for n in x])
            ax.set_title(f"{title} · {ylabel}", loc="left", fontweight="bold")
            ax.set_xlabel("Training observations")
            ax.grid(color="#e0e4e8")
            ax.spines[["top", "right"]].set_visible(False)
            if column == 0:
                ax.legend(loc="best", frameon=False)
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.reports, args.output)


if __name__ == "__main__":
    main()
