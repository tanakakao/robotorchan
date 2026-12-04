"""Validate and summarize matched preference and contextual BO records."""

import argparse
import json
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

import torch

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

from ..common.comparison_summary import write_csv

CONTROLS = {"preference": "random_pair", "contextual": "blind_logei"}


def read_campaign(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    expected = {
        (scenario, method, seed)
        for scenario, methods in manifest["methods"].items()
        for method in methods
        for seed in manifest["seeds"]
    }
    pairs = defaultdict(set)
    records = {}
    with (directory / "results.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            scenario, _, seed = key = row["scenario"], row["method"], row["seed"]
            if key not in expected or key in records or row["status"] not in ("ok", "error"):
                raise ValueError(f"Unexpected run {key}.")
            records[key] = row
            if row["status"] == "error":
                continue
            context_schedule = validate_trajectory(row, manifest)
            pairs[scenario, seed].add(
                (row["initial_sha256"], row["heldout_sha256"], context_schedule)
            )
    if set(records) != expected or any(len(group) != 1 for group in pairs.values()):
        raise ValueError("Missing runs or mismatched initial, test, or context data.")
    return manifest, records


def validate_trajectory(row, manifest):
    entries = row["history"]
    if row["scenario"] == "preference":
        checkpoints = range(
            manifest["preference_initial_queries"], manifest["preference_total_queries"] + 1
        )
        for point in entries:
            if (
                not 0 <= point["heldout_accuracy"] <= 1
                or not 0 <= point["recommendation"] <= 1
                or not isfinite(point["regret"])
                or point["regret"] < 0
            ):
                raise ValueError("Invalid preference prediction.")
        for point in entries[:-1]:
            if (
                len(point["query"]) != 2
                or not all(0 <= x <= 1 for x in point["query"])
                or point["preferred_index"] not in (0, 1)
            ):
                raise ValueError("Invalid preference observation.")
        context_schedule = ()
    else:
        initial = manifest["contextual_initial_evaluations"]
        checkpoints = range(initial + 1, initial + manifest["contextual_new_evaluations"] + 1)
        for point in entries:
            x, c = point["decision"], point["context"]
            if not (
                0 <= x <= 1
                and 0 <= c <= 1
                and isclose(point["regret"], (x - c) ** 2)
                and isclose(point["objective"], 1 - point["regret"])
            ):
                raise ValueError("Invalid contextual observation.")
        contexts = row["heldout_contexts"]
        decisions = row["heldout_recommendations"]
        if (
            len(contexts) != manifest["heldout_contexts"]
            or len(decisions) != len(contexts)
            or not all(0 <= x <= 1 for x in decisions)
            or not isclose(
                row["heldout_policy_regret"],
                mean((x - c) ** 2 for x, c in zip(decisions, contexts, strict=True)),
                abs_tol=1e-14,
            )
        ):
            raise ValueError("Invalid held-out contextual policy.")
        context_schedule = tuple(p["context"] for p in entries)
    if [p["evaluations"] for p in entries] != list(checkpoints):
        raise ValueError("Invalid evaluation budget.")
    return context_schedule


def scores(row):
    history = row["history"]
    if row["scenario"] == "preference":
        return {
            "recommendation_regret": history[-1]["regret"],
            "heldout_accuracy": history[-1]["heldout_accuracy"],
        }
    return {
        "cumulative_online_regret": sum(p["regret"] for p in history),
        "heldout_policy_regret": row["heldout_policy_regret"],
    }


def values_over_time(row):
    if row["scenario"] == "preference":
        return {
            "recommendation_regret": [p["regret"] for p in row["history"]],
            "heldout_accuracy": [p["heldout_accuracy"] for p in row["history"]],
        }
    total = 0.0
    cumulative = []
    for point in row["history"]:
        total += point["regret"]
        cumulative.append(total)
    return {"cumulative_online_regret": cumulative}


def seconds(row):
    return sum(p["fit_seconds"] + p.get("propose_seconds", 0) for p in row["history"]) + row.get(
        "final_fit_seconds", 0
    )


def summarize(manifest, records, output):
    summary, differences, curves = [], [], []
    seeds = manifest["seeds"]
    for scenario, methods in manifest["methods"].items():
        for method in methods:
            successful = {
                seed: records[scenario, method, seed]
                for seed in seeds
                if records[scenario, method, seed]["status"] == "ok"
            }
            meta = {"scenario": scenario, "method": method}
            metrics = defaultdict(dict)
            for seed, row in successful.items():
                for name, value in scores(row).items():
                    metrics[name][seed] = value
            summary.append(
                {
                    **meta,
                    "planned": len(seeds),
                    "completed": len(successful),
                    "median_fit_and_propose_seconds": median(map(seconds, successful.values()))
                    if successful
                    else None,
                    **{name: median(values.values()) for name, values in metrics.items()},
                }
            )
            trace = defaultdict(list)
            for row in successful.values():
                for name, values in values_over_time(row).items():
                    trace[name].append(values)
            for name, traces in trace.items():
                budget = [p["evaluations"] for p in next(iter(successful.values()))["history"]]
                for n, values in zip(budget, zip(*traces, strict=True), strict=True):
                    lo, mid, hi = torch.quantile(
                        torch.tensor(values, dtype=torch.double),
                        torch.tensor([0.25, 0.5, 0.75], dtype=torch.double),
                    ).tolist()
                    curves.append(
                        dict(**meta, metric=name, evaluations=n, p25=lo, median=mid, p75=hi)
                    )
            references = () if method == CONTROLS[scenario] else (CONTROLS[scenario],)
            if method.startswith("robotorchan_"):
                references += (next(m for m in methods if m.startswith("botorch_")),)
            for reference in references:
                for metric, lhs in metrics.items():
                    common = [
                        seed for seed in lhs if records[scenario, reference, seed]["status"] == "ok"
                    ]
                    if len(common) < 2:
                        continue
                    a = {seed: torch.tensor([lhs[seed]], dtype=torch.double) for seed in common}
                    b = {
                        seed: torch.tensor(
                            [scores(records[scenario, reference, seed])[metric]], dtype=torch.double
                        )
                        for seed in common
                    }
                    d = compare_paired_bootstrap(a, b, n_resamples=10_000).difference
                    differences.append(
                        dict(
                            **meta,
                            reference=reference,
                            metric=metric,
                            pairs=len(common),
                            mean_delta=d.mean.item(),
                            lower=d.lower.item(),
                            upper=d.upper.item(),
                        )
                    )
    write_csv(
        output / "summary.csv",
        (
            "scenario",
            "method",
            "planned",
            "completed",
            "median_fit_and_propose_seconds",
            "recommendation_regret",
            "heldout_accuracy",
            "cumulative_online_regret",
            "heldout_policy_regret",
        ),
        summary,
    )
    write_csv(
        output / "paired.csv",
        (
            "scenario",
            "method",
            "reference",
            "metric",
            "pairs",
            "mean_delta",
            "lower",
            "upper",
        ),
        differences,
    )
    write_csv(
        output / "curves.csv",
        (
            "scenario",
            "method",
            "metric",
            "evaluations",
            "p25",
            "median",
            "p75",
        ),
        curves,
    )
    return curves


def plot(curves, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("recommendation_regret", "Recommendation regret", "Preference queries"),
        ("heldout_accuracy", "Held-out pair accuracy", "Preference queries"),
        ("cumulative_online_regret", "Cumulative contextual regret", "Objective evaluations"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (metric, title, label) in zip(axes, panels, strict=True):
        selected = [row for row in curves if row["metric"] == metric]
        methods = tuple(dict.fromkeys(r["method"] for r in selected))
        for i, method in enumerate(methods):
            rows = [r for r in selected if r["method"] == method]
            x, lo, mid, hi = ([r[k] for r in rows] for k in ("evaluations", "p25", "median", "p75"))
            name = method.replace("_", " ")
            (line,) = ax.plot(
                x, mid, label=name, linestyle=("-", "-", "--")[i], linewidth=(1.7, 3.1, 1.4)[i]
            )
            if i < 2:
                ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.13)
        ax.set_title(title, loc="left")
        ax.set_xlabel(label)
        ax.set_xticks(sorted({r["evaluations"] for r in selected}))
        ax.grid(alpha=0.25)
        if methods:
            ax.legend(loc="best", fontsize="small")
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest, records = read_campaign(args.campaign)
    args.output.mkdir(parents=True, exist_ok=False)
    curves = summarize(manifest, records, args.output)
    plot(curves, args.output / "learning_curves.png")


if __name__ == "__main__":
    main()
