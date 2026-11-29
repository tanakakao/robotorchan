"""Plot paired differences for the primary predictive metrics in Phase 5."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASK_METRICS = {
    "regression": ("Regression", "rmse", "RMSE"),
    "binary": ("Binary classification", "brier", "Brier score"),
    "multiclass": ("Multiclass classification", "brier", "Brier score"),
    "ordinal": ("Ordinal regression", "ranked_probability_score", "Ranked Probability Score"),
}
METHOD_LABELS = {
    "botorch_gp": "BoTorch GP",
    "sklearn_logistic": "Logistic Regression",
    "sklearn_rf": "Random Forest",
}


def plot(paired, output):
    with paired.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), layout="constrained")
    for (task, (title, metric, label)), ax in zip(TASK_METRICS.items(), axes.flat, strict=True):
        selected = [
            row
            for row in rows
            if row["task"] == task
            and row["metric"] == metric
            and row["reference"] == "robotorchan_gp"
        ]
        selected.sort(key=lambda row: (row["method"], row["split"]))
        ax.axvline(0, color="#52616b", linestyle="--", linewidth=1)
        labels = []
        for index, row in enumerate(selected):
            lo, mid, hi = (float(row[k]) for k in ("ci_lower", "mean_difference", "ci_upper"))
            shifted = row["split"] == "shifted"
            color = "#906116" if shifted else "#126963"
            split = "Shifted" if shifted else "In-domain"
            name = METHOD_LABELS.get(row["method"], row["method"])
            labels.append(f"{name} · {split}")
            ax.hlines(index, lo, hi, color=color, linewidth=2)
            ax.plot(mid, index, marker="D" if shifted else "o", color=color, ms=5)
        ax.set_yticks(list(range(len(labels))), labels)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(label)
        ax.xaxis.grid(color="#e0e4e8")
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.supxlabel("Method minus robotorchan GP · paired mean and 95% bootstrap interval")
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.paired, args.output)


if __name__ == "__main__":
    main()
