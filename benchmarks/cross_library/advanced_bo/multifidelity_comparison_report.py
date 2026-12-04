"""Validate cost ledgers and compare paid target observations at equal cost."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

import torch

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

from ..common.comparison_summary import write_csv

LABELS = {
    "target_sobol": ("Target Sobol", "#696e75", ":"),
    "target_logei": ("Target LogEI", "#9d573c", "-."),
    "mfkg_uniform": ("MFKG, uniform weight", "#66518d", "--"),
    "mfkg_cost": ("robotorchan cost-aware MFKG", "#08786c", "-"),
    "botorch_mfkg_cost": ("BoTorch cost-aware MFKG", "#294e62", ":"),
}


def validate(campaign):
    manifest = json.loads((campaign / "manifest.json").read_text())
    cost_table = {float(level): cost for level, cost in manifest["fidelity_cost_units"].items()}
    cap = manifest["online_budget_units"]
    table = {}
    initial = defaultdict(set)
    with (campaign / "results.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["problem"], row["method"], row["seed"]
            if key in table or row["status"] not in {"ok", "error"}:
                raise ValueError(f"Invalid run key or status {key}")
            table[key] = row
            if row["status"] == "error":
                continue
            initial[key[0], key[2]].add(
                (row["initial_sha256"], row["initial_cost_units"], row["initial_best_target"])
            )
            initial_cost = manifest["initial_designs_per_fidelity"] * sum(cost_table.values())
            if row["initial_cost_units"] != initial_cost:
                raise ValueError(f"Invalid initial charge {key}")
            spent, best = 0, row["initial_best_target"]
            for step in row["steps"]:
                cost = cost_table.get(step["fidelity"])
                if cost != step["cost_units"]:
                    raise ValueError(f"Incorrect evaluation charge {key}")
                spent += cost
                if spent != step["online_spent_units"] or spent > cap:
                    raise ValueError(f"Cost ledger failed for {key}")
                if not isfinite(step["objective"]) or not 0 <= step["design"] <= 1:
                    raise ValueError(f"Invalid objective or candidate {key}")
                if step["fidelity"] == 1:
                    best = min(best, step["objective"])
                if step["best_observed_target"] != best:
                    raise ValueError(f"Inaccurate target incumbent {key}")
                if not step["terminal"] and spent + cost_table[1.0] > cap:
                    raise ValueError(f"Terminal charge was not reserved for {key}")
            steps = row["steps"]
            if not steps or [s["terminal"] for s in steps] != [False] * (len(steps) - 1) + [True]:
                raise ValueError(f"Invalid terminal evaluation for {key}")
            if steps[-1]["fidelity"] != 1:
                raise ValueError(f"The terminal query must use target fidelity for {key}")
            if key[1].startswith("target_") and (
                spent != cap or any(s["fidelity"] != 1 for s in steps)
            ):
                raise ValueError(f"Invalid target-only run {key}")
    expected = {
        (p, m, s)
        for p in manifest["problems"]
        for m in manifest["methods"]
        for s in manifest["seeds"]
    }
    if set(table) != expected or any(len(values) > 1 for values in initial.values()):
        raise ValueError("Incomplete run grid or unmatched initial designs.")
    return manifest, table


def cost_trace(row, grid):
    steps = iter(row["steps"])
    step = next(steps, None)
    incumbent = row["initial_best_target"]
    for cap in grid:
        while step is not None and step["online_spent_units"] <= cap:
            incumbent = step["best_observed_target"]
            step = next(steps, None)
        yield incumbent


def final_values(series, seeds):
    return {
        seed: torch.tensor([series[seed]["steps"][-1]["best_observed_target"]], dtype=torch.double)
        for seed in seeds
    }


def report(manifest, table, output):
    final, paired, curves = [], [], []
    cap = manifest["online_budget_units"]
    scale = manifest["cost_units_per_unit"]
    grid = list(range(0, cap + 1))
    for problem in manifest["problems"]:
        seed_rows = {
            method: {
                seed: row
                for seed in manifest["seeds"]
                if (row := table[problem, method, seed])["status"] == "ok"
            }
            for method in manifest["methods"]
        }
        for method, rows in seed_rows.items():
            meta = {"problem": problem, "method": method}
            trajectories = [r["steps"] for r in rows.values()]
            final.append(
                {
                    **meta,
                    "planned": len(manifest["seeds"]),
                    "successful": len(rows),
                    "median_final_target": median(
                        s[-1]["best_observed_target"] for s in trajectories
                    )
                    if rows
                    else None,
                    "median_online_cost": median(
                        s[-1]["online_spent_units"] / scale for s in trajectories
                    )
                    if rows
                    else None,
                    "low_fidelity_queries": sum(
                        p["fidelity"] != 1 for s in trajectories for p in s
                    ),
                    "target_queries": sum(p["fidelity"] == 1 for s in trajectories for p in s),
                }
            )
            comparisons = (
                ("target_logei", "mfkg_uniform")
                if method == "mfkg_cost"
                else (("target_logei",) if method != "target_logei" else ())
            )
            for name in comparisons:
                reference = seed_rows[name]
                common = sorted(rows.keys() & reference.keys())
                if len(common) < 2:
                    continue
                difference = compare_paired_bootstrap(
                    final_values(rows, common),
                    final_values(reference, common),
                    n_resamples=10_000,
                ).difference
                paired.append(
                    {
                        **meta,
                        "reference": name,
                        "pairs": len(common),
                        "mean_delta": difference.mean.item(),
                        "lower": difference.lower.item(),
                        "upper": difference.upper.item(),
                    }
                )
            if rows:
                vectors = torch.tensor(
                    [list(cost_trace(r, grid)) for r in rows.values()], dtype=torch.double
                )
                for cost, column in zip(grid, vectors.T, strict=True):
                    lo, med, hi = torch.quantile(column, column.new_tensor([0.25, 0.5, 0.75]))
                    curves.append(
                        dict(
                            **meta,
                            online_cost=cost / scale,
                            seeds=len(rows),
                            p25=lo.item(),
                            median=med.item(),
                            p75=hi.item(),
                        )
                    )
    keys = ("problem", "method")
    write_csv(
        output / "summary.csv",
        (
            *keys,
            "planned",
            "successful",
            "median_final_target",
            "median_online_cost",
            "low_fidelity_queries",
            "target_queries",
        ),
        final,
    )
    write_csv(
        output / "paired.csv", (*keys, "reference", "pairs", "mean_delta", "lower", "upper"), paired
    )
    write_csv(
        output / "cost-curves.csv", (*keys, "online_cost", "seeds", "p25", "median", "p75"), curves
    )
    return curves


def plot(manifest, curves, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, len(manifest["problems"]), figsize=(10, 4), layout="constrained", squeeze=False
    )
    for ax, problem in zip(axes[0], manifest["problems"], strict=True):
        for method in manifest["methods"]:
            subset = [r for r in curves if (r["problem"], r["method"]) == (problem, method)]
            if not subset:
                continue
            x, mid, lo, hi = (
                [r[k] for r in subset] for k in ("online_cost", "median", "p25", "p75")
            )
            label, color, style = LABELS[method]
            ax.step(x, mid, where="post", label=label, color=color, linestyle=style)
            if method != "botorch_mfkg_cost":
                ax.fill_between(x, lo, hi, step="post", color=color, alpha=0.09)
        ax.set_title(problem.capitalize(), loc="left", fontweight="bold")
        ax.set_xlabel("Online evaluation cost")
        ax.grid(alpha=0.28)
    axes[0, 0].set_ylabel("Best paid target-fidelity value")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest, table = validate(args.campaign)
    args.output.mkdir(parents=True, exist_ok=False)
    curves = report(manifest, table, args.output)
    plot(manifest, curves, args.output / "cost-curves.png")


if __name__ == "__main__":
    main()
