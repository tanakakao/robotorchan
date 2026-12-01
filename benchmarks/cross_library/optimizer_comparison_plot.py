"""Plot acquisition quality against the measured number of evaluated batches."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES = {
    "continuous_linear": "Continuous + linear constraint",
    "mixed_box": "Mixed",
    "mixed_linear": "Mixed + linear constraint",
}
METHODS = {
    "botorch": ("BoTorch", "#126963", "o"),
    "robotorchan_botorch": ("robotorchan BoTorch dispatch", "#313b44", "x"),
    "random": ("Random", "#8e604d", "s"),
    "sobol": ("Sobol", "#5f6590", "D"),
    "de": ("Differential Evolution", "#b5536c", "P"),
    "ga": ("Genetic Algorithm", "#906116", "^"),
    "pso": ("Particle Swarm", "#42778b", "v"),
}


def plot(summary, output):
    scores = {}
    with summary.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["metric"] in {"evaluations", "acquisition_value"}:
                scores[(row["task"], row["method"], row["metric"])] = float(row["median"])
    evaluation_counts = [value for (*_, metric), value in scores.items() if metric == "evaluations"]
    left = min(9, min(evaluation_counts, default=10) * 0.85)
    right = max(3800, max(evaluation_counts, default=3000) * 1.15)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.0), layout="constrained")
    legend = {}
    for index, q in enumerate((1, 4)):
        for ax, (case, title) in zip(axes[index], CASES.items(), strict=True):
            task = f"{case}_q{q}"
            for method, (name, color, marker) in METHODS.items():
                x = scores.get((task, method, "evaluations"))
                y = scores.get((task, method, "acquisition_value"))
                if x is not None and y is not None:
                    legend[name] = ax.scatter(x, y, marker=marker, color=color, s=48, label=name)
            ax.set_xscale("log")
            ax.set_xticks(
                [10, 30, 100, 300, 1000, 3000], ["10", "30", "100", "300", "1,000", "3,000"]
            )
            ax.set_xlim(left, right)
            ax.tick_params(axis="x", which="minor", bottom=False)
            ax.set_title(f"{title} · q={q}", loc="left", fontweight="bold", fontsize=10)
            ax.grid(color="#dce1e5", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Median acquisition batches scored (log scale)")
    fig.supylabel("Median final acquisition value")
    fig.legend(legend.values(), legend.keys(), loc="outside upper center", ncol=4, frameon=False)
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.summary, args.output)


if __name__ == "__main__":
    main()
