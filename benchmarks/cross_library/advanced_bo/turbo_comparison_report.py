"""Validate and summarize the paired high-dimensional TuRBO campaign."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

import torch

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

from ..common.comparison_summary import write_csv

COLORS = {"sobol": "#7a7775", "global_ts": "#456889", "turbo_1": "#007a73", "turbo_3": "#a34f27"}


def load(campaign):
    manifest = json.loads((campaign / "manifest.json").read_text())
    seeds, methods = manifest["seeds"], manifest["methods"]
    initial, steps, q = (manifest[key] for key in ("initial", "steps", "q"))
    trials = {}
    signatures = defaultdict(set)
    with (campaign / "results.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            problem, method, seed = key = (row["problem"], row["method"], row["seed"])
            if key in trials or row["status"] not in {"ok", "error"}:
                raise ValueError(f"Invalid record {key}")
            trials[key] = row
            if row["status"] == "error":
                continue
            signatures[problem, seed].add((row["initial_sha256"], row["initial_regret"]))
            trajectory = row["history"]
            if [point["evaluations"] for point in trajectory] != [
                initial + n * q for n in range(1, steps + 1)
            ]:
                raise ValueError(f"Unexpected evaluation budget for {key}")
            previous = row["initial_regret"]
            for point in trajectory:
                values = point["observed"]
                if len(values) != q or not all(isfinite(v) for v in values):
                    raise ValueError(f"Invalid observed batch for {key}")
                previous = min(previous, max(0.0, -max(values)))
                if point["regret"] != previous:
                    raise ValueError(f"Invalid incumbent for {key}")
                counts = point["region_counts"]
                if method == "turbo_3" and (len(counts) != manifest["regions"] or sum(counts) != q):
                    raise ValueError(f"Invalid regional counts for {key}")
    expected = {(p, m, s) for p in manifest["problems"] for m in methods for s in seeds}
    if set(trials) != expected or any(len(group) > 1 for group in signatures.values()):
        raise ValueError("Incomplete campaign or mismatched initial design.")
    return manifest, trials


def summaries(manifest, trials, output):
    final, paired, curves = [], [], []
    seeds = manifest["seeds"]
    for problem in manifest["problems"]:
        reference = {
            seed: torch.tensor([r["history"][-1]["regret"]], dtype=torch.double)
            for seed in seeds
            if (r := trials[problem, "global_ts", seed])["status"] == "ok"
        }
        for method in manifest["methods"]:
            runs = {
                s: trials[problem, method, s]
                for s in seeds
                if trials[problem, method, s]["status"] == "ok"
            }
            meta = {"problem": problem, "method": method}
            values = {
                seed: torch.tensor([r["history"][-1]["regret"]], dtype=torch.double)
                for seed, r in runs.items()
            }
            lapsed = [
                sum(b["fit_and_propose_seconds"] for b in r["history"]) for r in runs.values()
            ]
            final.append(
                {
                    **meta,
                    "planned": len(seeds),
                    "successful": len(values),
                    "median_final_regret": median(v.item() for v in values.values())
                    if values
                    else None,
                    "median_fit_and_propose_seconds": median(lapsed) if lapsed else None,
                }
            )
            common = sorted(values.keys() & reference.keys())
            if method != "global_ts" and len(common) >= 2:
                fit = compare_paired_bootstrap(
                    {s: values[s] for s in common},
                    {s: reference[s] for s in common},
                    n_resamples=10_000,
                ).difference
                paired.append(
                    {
                        **meta,
                        "reference": "global_ts",
                        "pairs": len(common),
                        "mean_regret_delta": fit.mean.item(),
                        "lower": fit.lower.item(),
                        "upper": fit.upper.item(),
                    }
                )
            if runs:
                points = torch.tensor(
                    [
                        [r["initial_regret"], *(b["regret"] for b in r["history"])]
                        for r in runs.values()
                    ],
                    dtype=torch.double,
                )
                for n, column in enumerate(points.T):
                    p25, med, p75 = torch.quantile(column, column.new_tensor([0.25, 0.5, 0.75]))
                    curves.append(
                        {
                            **meta,
                            "evaluations": manifest["initial"] + n * manifest["q"],
                            "seeds": len(runs),
                            "p25": p25.item(),
                            "median": med.item(),
                            "p75": p75.item(),
                        }
                    )
    fields = ("problem", "method")
    write_csv(
        output / "summary.csv",
        (*fields, "planned", "successful", "median_final_regret", "median_fit_and_propose_seconds"),
        final,
    )
    write_csv(
        output / "paired.csv",
        (*fields, "reference", "pairs", "mean_regret_delta", "lower", "upper"),
        paired,
    )
    write_csv(
        output / "curves.csv", (*fields, "evaluations", "seeds", "p25", "median", "p75"), curves
    )
    return curves


def plot(manifest, curves, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(manifest["problems"]), figsize=(10, 4), layout="constrained")
    titles = {
        "ackley20": "Ackley · 20 dimensions",
        "sparse_sphere_50": "Sparse sphere · 50 dimensions",
    }
    labels = {
        "sobol": "Sobol",
        "global_ts": "Global TS",
        "turbo_1": "TuRBO-1",
        "turbo_3": "TuRBO-3",
    }
    for ax, problem in zip(axes, manifest["problems"], strict=True):
        for method in manifest["methods"]:
            rows = [r for r in curves if (r["problem"], r["method"]) == (problem, method)]
            if rows:
                x, y, lo, hi = (
                    [r[k] for r in rows] for k in ("evaluations", "median", "p25", "p75")
                )
                ax.plot(x, y, color=COLORS[method], marker="o", ms=3, label=labels[method])
                ax.fill_between(x, lo, hi, color=COLORS[method], alpha=0.12)
        ax.set_title(titles[problem], loc="left", fontweight="bold")
        ax.set_xlabel("Objective evaluations")
        steps = manifest["steps"]
        ax.set_xticks(
            [
                manifest["initial"] + n * manifest["q"]
                for n in range(0, steps + 1, max(1, steps // 3))
            ]
        )
        ax.grid(color="#dfe3e8")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Simple regret")
    axes[0].legend(frameon=False)
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest, trials = load(args.campaign)
    args.output.mkdir(parents=True, exist_ok=False)
    curves = summaries(manifest, trials, args.output)
    plot(manifest, curves, args.output / "regret.png")


if __name__ == "__main__":
    main()
