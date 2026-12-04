"""Validate matched designs and summarize transfer or combinatorial trajectories."""

import argparse
import json
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import torch

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

from ..common.comparison_summary import write_csv


def load(campaign):
    manifest = json.loads((campaign / "manifest.json").read_text())
    expected = {(s, m, seed) for s, m in manifest["cells"] for seed in manifest["seeds"]}
    transfer = "target_optimum" in manifest
    initial, steps = manifest["initial"], manifest["steps"]
    rows = {}
    signatures = defaultdict(set)
    with (campaign / "results.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            scenario, method, seed = key = (row["scenario"], row["method"], row["seed"])
            if key not in expected or key in rows or row["status"] not in {"error", "ok"}:
                raise ValueError(f"Invalid trial {key}")
            rows[key] = row
            if row["status"] == "error":
                continue
            signature = seed if transfer else (scenario, seed)
            signatures[signature].add((row["initial_sha256"], row["initial_regret"]))
            regret = row["initial_regret"]
            if len(row["history"]) != steps:
                raise ValueError(f"Invalid evaluation budget for {key}")
            optimum = 0 if transfer else int(scenario.removeprefix("binary")) + 2
            for index, point in enumerate(row["history"], start=initial + 1):
                value = point["objective"]
                regret = min(regret, optimum - value)
                if not isfinite(value) or (point["evaluations"], point["regret"]) != (
                    index,
                    regret,
                ):
                    raise ValueError(f"Invalid incumbent for {key}")
                if transfer:
                    weights = point["model_weights"]
                    count = 1 if method == "target_ei" else 2
                    if len(weights) != count or min(weights) < 0 or not isclose(sum(weights), 1):
                        raise ValueError(f"Invalid model weights for {key}")
    if set(rows) != expected or any(len(values) != 1 for values in signatures.values()):
        raise ValueError("Incomplete campaign or mismatched initial observations.")
    return manifest, rows, transfer


def compare(manifest, rows, transfer, output):
    scenarios = list(dict.fromkeys(s for s, _ in manifest["cells"] if s != "shared"))
    metrics, paired, curves = [], [], []
    seeds = manifest["seeds"]
    initial = manifest["initial"]
    midpoint = manifest["steps"] // 2
    for scenario in scenarios:
        control = ("shared", "target_ei") if transfer else (scenario, "sobol")
        cells = list(
            dict.fromkeys([control, *(tuple(c) for c in manifest["cells"] if c[0] == scenario)])
        )
        baseline = {s: rows[*control, s] for s in seeds if rows[*control, s]["status"] == "ok"}
        for cell in cells:
            method = cell[1]
            cases = {s: rows[*cell, s] for s in seeds if rows[*cell, s]["status"] == "ok"}
            traces = {
                seed: [row["initial_regret"], *(p["regret"] for p in row["history"])]
                for seed, row in cases.items()
            }
            final = [r[-1] for r in traces.values()]
            common = sorted(cases.keys() & baseline.keys())
            meta = {"scenario": scenario, "method": method}
            record = {
                **meta,
                "planned": len(seeds),
                "completed": len(cases),
                "median_final_regret": median(final) if final else None,
                "median_fit_and_propose_seconds": median(
                    sum(p["fit_and_propose_seconds"] for p in row["history"])
                    for row in cases.values()
                )
                if cases
                else None,
            }
            if transfer:
                record["median_final_source_weight"] = (
                    median(sum(row["history"][-1]["model_weights"][:-1]) for row in cases.values())
                    if cases
                    else None
                )
            else:
                record["optimum_discoveries"] = sum(value == 0.0 for value in final)
            metrics.append(record)
            for checkpoint, values in enumerate(zip(*traces.values(), strict=True)):
                column = torch.tensor(values, dtype=torch.double)
                lo, mid, hi = torch.quantile(column, column.new_tensor([0.25, 0.5, 0.75]))
                curves.append(
                    dict(
                        **meta,
                        evaluations=initial + checkpoint,
                        seeds=len(cases),
                        p25=lo.item(),
                        median=mid.item(),
                        p75=hi.item(),
                    )
                )
            if cell == control or len(common) < 2:
                continue
            for step in (midpoint, manifest["steps"]):
                lhs = {s: torch.tensor([traces[s][step]], dtype=torch.double) for s in common}
                rhs = {
                    s: torch.tensor(
                        [baseline[s]["history"][step - 1]["regret"]], dtype=torch.double
                    )
                    for s in common
                }
                d = compare_paired_bootstrap(lhs, rhs, n_resamples=10_000).difference
                paired.append(
                    dict(
                        **meta,
                        reference=control[1],
                        evaluations=initial + step,
                        pairs=len(common),
                        mean_delta=d.mean.item(),
                        lower=d.lower.item(),
                        upper=d.upper.item(),
                    )
                )
    fields = ("scenario", "method")
    extra = "median_final_source_weight" if transfer else "optimum_discoveries"
    write_csv(
        output / "summary.csv",
        (
            *fields,
            "planned",
            "completed",
            "median_final_regret",
            "median_fit_and_propose_seconds",
            extra,
        ),
        metrics,
    )
    write_csv(
        output / "paired.csv",
        (*fields, "reference", "evaluations", "pairs", "mean_delta", "lower", "upper"),
        paired,
    )
    write_csv(
        output / "curves.csv", (*fields, "evaluations", "seeds", "p25", "median", "p75"), curves
    )
    return curves, scenarios


def plot(curves, scenarios, output, transfer):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, len(scenarios), figsize=(10, 4.2), layout="constrained", squeeze=False
    )
    methods = list(dict.fromkeys(r["method"] for r in curves))
    styles = ("-", "--", "-.", ":", "-", "--", "-.", ":", "-")
    cmap = plt.get_cmap("tab10")
    legend = {}
    for ax, scenario in zip(axes[0], scenarios, strict=True):
        for index, method in enumerate(methods):
            rows = [r for r in curves if (r["scenario"], r["method"]) == (scenario, method)]
            if not rows:
                continue
            x, mid, lo, hi = ([r[k] for r in rows] for k in ("evaluations", "median", "p25", "p75"))
            label = method.replace("_", " ")
            (line,) = ax.plot(
                x,
                mid,
                color=cmap(index),
                linestyle=styles[index % len(styles)],
                marker="o",
                ms=3,
                label=label,
            )
            legend[label] = line
            if transfer:
                ax.fill_between(x, lo, hi, color=cmap(index), alpha=0.10)
        ax.set_title(
            scenario.capitalize() if transfer else f"{scenario[6:]} binary variables",
            loc="left",
            fontweight="bold",
        )
        ax.set_xlabel("Target evaluations" if transfer else "Objective evaluations")
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Simple regret")
    fig.legend(legend.values(), legend.keys(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest, rows, transfer = load(args.campaign)
    args.output.mkdir(parents=True, exist_ok=False)
    curves, scenarios = compare(manifest, rows, transfer, args.output)
    plot(curves, scenarios, args.output / "regret.png", transfer)


if __name__ == "__main__":
    main()
