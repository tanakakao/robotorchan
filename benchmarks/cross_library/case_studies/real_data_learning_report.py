"""Validate paid-label and candidate histories and produce paired summaries."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np
import torch
from advanced_bo_comparison_report import distribution
from comparison_summary import write_csv
from real_data_learning_comparison import METHODS, SETTINGS, design, load

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

METRICS = {
    "steel": ("macro_f1", "balanced_accuracy", "accuracy", "log_loss", "brier", "ece"),
    "descriptors": ("gap_kelvin",),
}
CONTRASTS = {
    "steel": (
        ("gp_entropy", "gp_random"),
        ("logistic_entropy", "logistic_random"),
        ("gp_random", "logistic_random"),
        ("gp_entropy", "logistic_entropy"),
    ),
    "descriptors": (
        ("raw_logei", "random"),
        ("pca_logei", "random"),
        ("pls_logei", "random"),
        ("pca_logei", "raw_logei"),
        ("pls_logei", "raw_logei"),
    ),
}
LABELS = {
    "gp_random": "Variational GP / random",
    "gp_entropy": "Variational GP / entropy",
    "logistic_random": "Logistic regression / random",
    "logistic_entropy": "Logistic regression / entropy",
    "random": "Random",
    "raw_logei": "81 descriptors + LogEI",
    "pca_logei": "PCA (4) + LogEI",
    "pls_logei": "PLS (4) + LogEI",
}


def verify(case, row, x, y):
    pool, _, initial = design(case, x, y, row["seed"])
    seen, allowed = set(), set(pool.tolist())
    settings = SETTINGS[case]
    budgets = range(settings["initial"], settings["budget"] + 1, settings["batch"])
    stages = row["stages"]
    if len(stages) > len(budgets) or row["status"] not in {"ok", "error"}:
        raise ValueError("Invalid number of stages or trial status.")
    if row["status"] == "ok" and len(stages) != len(budgets):
        raise ValueError("A successful trial must use the full budget.")
    if row["status"] == "error" and not row.get("error"):
        raise ValueError("A failed trial must include an error record.")
    for n, stage in zip(budgets, stages, strict=False):
        ids = stage["new_ids"]
        if n == len(initial) and ids != initial:
            raise ValueError("Initial observations differ across methods.")
        if (
            stage["evaluations"] != n
            or len(ids) != n - len(seen)
            or len(set(ids)) != len(ids)
            or any(type(i) is not int or i in seen or i not in allowed for i in ids)
        ):
            raise ValueError("Duplicate, held-out, or invalid observation ID or budget.")
        seen.update(ids)
        metrics = stage["metrics"]
        elapsed = stage["stage_seconds"]
        if set(metrics) != set(METRICS[case]) or any(not isfinite(v) for v in metrics.values()):
            raise ValueError("Missing or nonfinite metrics.")
        if not isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid elapsed time.")
        if case == "descriptors" and not isclose(
            metrics["gap_kelvin"], (y.max() - y[sorted(seen)].max()).item(), abs_tol=1e-10
        ):
            raise ValueError("Recorded gap differs from source data.")


def finals(case, stages):
    values = dict(stages[-1]["metrics"])
    if case == "steel":
        x = [stage["evaluations"] for stage in stages]
        f1 = [stage["metrics"]["macro_f1"] for stage in stages]
        values["macro_f1_aulc"] = float(np.trapezoid(f1, x) / (x[-1] - x[0]))
    return values


def aggregate(case, seeds, results):
    summary, curves, paired = [], [], []
    values = {}
    for method in METHODS[case]:
        cohort = {
            seed: results[method, seed]["stages"]
            for seed in seeds
            if results[method, seed]["status"] == "ok"
        }
        values[method] = {seed: finals(case, stages) for seed, stages in cohort.items()}
        metrics = METRICS[case] + (("macro_f1_aulc",) if case == "steel" else ())
        for metric in metrics:
            samples = [row[metric] for row in values[method].values()]
            summary.append(
                dict(
                    case=case,
                    method=method,
                    metric=metric,
                    planned=len(seeds),
                    completed=len(cohort),
                    **distribution(samples),
                )
            )
        settings = SETTINGS[case]
        for pos, n in enumerate(
            range(settings["initial"], settings["budget"] + 1, settings["batch"])
        ):
            for metric in METRICS[case]:
                samples = [stages[pos]["metrics"][metric] for stages in cohort.values()]
                curves.append(
                    dict(
                        case=case,
                        method=method,
                        metric=metric,
                        evaluations=n,
                        completed=len(cohort),
                        **distribution(samples),
                    )
                )
    for method, reference in CONTRASTS[case]:
        left, right = values[method], values[reference]
        common = sorted(left.keys() & right.keys())
        if len(common) < 2:
            continue
        for metric in left[common[0]]:
            mapping = [
                {s: torch.tensor([rows[s][metric]], dtype=torch.double) for s in common}
                for rows in (left, right)
            ]
            ci = compare_paired_bootstrap(*mapping, n_resamples=10_000).difference
            paired.append(
                dict(
                    case=case,
                    method=method,
                    reference=reference,
                    metric=metric,
                    pairs=len(common),
                    mean_difference=ci.mean.item(),
                    ci95_lower=ci.lower.item(),
                    ci95_upper=ci.upper.item(),
                )
            )
    return summary, curves, paired


def plot(curves, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4), layout="constrained")
    panels = (
        ("steel", "macro_f1", "Steel faults / macro F1", "Acquired labels"),
        ("steel", "log_loss", "Steel faults / log loss", "Acquired labels"),
        ("descriptors", "gap_kelvin", "Superconductors / gap (K)", "Evaluated candidates"),
    )
    for ax, (case, metric, title, xlabel) in zip(axes, panels, strict=True):
        for method in METHODS[case]:
            rows = [
                r
                for r in curves
                if (r["case"], r["metric"], r["method"]) == (case, metric, method)
                and r["completed"]
            ]
            if rows:
                x = [r["evaluations"] for r in rows]
                ax.plot(x, [r["median"] for r in rows], label=LABELS[method])
                ax.fill_between(x, [r["p25"] for r in rows], [r["p75"] for r in rows], alpha=0.12)
        ax.set(title=title, xlabel=xlabel)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.savefig(output, dpi=125)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.campaign / "manifest.json").read_text())
    if (
        manifest["methods"] != {case: list(methods) for case, methods in METHODS.items()}
        or manifest["settings"] != SETTINGS
    ):
        raise ValueError("Campaign settings differ from the protocol.")
    seeds = manifest["seeds"]
    summary, curves, paired = [], [], []
    for case, methods in METHODS.items():
        x, y = load(case, args.data_dir)
        if list(x.shape) != manifest["shapes"][case]:
            raise ValueError("Source shape differs from the campaign.")
        expected = {(method, seed) for method in methods for seed in seeds}
        results = {}
        with (args.campaign / f"{case}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row["method"], row["seed"]
                if key not in expected or key in results or row["case"] != case:
                    raise ValueError("Unexpected or duplicate trial.")
                verify(case, row, x, y)
                results[key] = row
        if expected != results.keys():
            raise ValueError("Missing trials.")
        case_summary, case_curves, case_pairs = aggregate(case, seeds, results)
        summary.extend(case_summary)
        curves.extend(case_curves)
        paired.extend(case_pairs)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("summary", summary), ("curves", curves), ("paired", paired)):
        if rows:
            write_csv(args.output / f"{name}.csv", list(rows[0]), rows)
    plot(curves, args.output / "learning-curves.png")


if __name__ == "__main__":
    main()
