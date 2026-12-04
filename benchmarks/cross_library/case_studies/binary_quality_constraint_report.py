"""Verify trial logs and summarize the binary quality-constraint benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.comparison_summary import distribution
from .binary_quality_constraint import BUDGET, INITIAL, METHODS, initial_ids
from .real_data_comparison import load_pool


def load(campaign, data_dir):
    manifest = json.loads((campaign / "manifest.json").read_text())
    runner = Path(__file__).with_name("binary_quality_constraint.py")
    runner_bytes = runner.read_bytes()
    # Reconstruct the exact pre-migration import block, retaining the runner body.
    previous = runner_bytes.replace(
        (
            b"from threadpoolctl import threadpool_limits\n"
            b"\n"
            b"from robotorchan.models import SingleTaskGP\n"
            b"from robotorchan.models.classification.binary import RandomForestBinaryClassifier\n"
            b"from robotorchan.semantics.probability import "
            b"ClassificationProbabilityOfFeasibility\n"
            b"\n"
            b"from ..optimization.run import git_commit\n"
            b"from ..surrogates import fit_classification_gp\n"
            b"from .real_data_comparison import MAXITER, SOURCES, botorch_scores, load_pool\n"
        ),
        (
            b"from real_data_comparison import MAXITER, SOURCES, botorch_scores, load_pool\n"
            b"from run import git_commit\n"
            b"from surrogates import fit_classification_gp\n"
            b"from threadpoolctl import threadpool_limits\n"
            b"\n"
            b"from robotorchan.models import SingleTaskGP\n"
            b"from robotorchan.models.classification.binary import RandomForestBinaryClassifier\n"
            b"from robotorchan.semantics.probability import "
            b"ClassificationProbabilityOfFeasibility\n"
        ),
        1,
    )
    # Preserve verification of archives created before the import-only rename.
    legacy_bytes = previous.replace(
        b"from real_data_comparison import ", b"from phase9 import "
    )
    valid_hashes = {
        hashlib.sha256(data).hexdigest() for data in (runner_bytes, previous, legacy_bytes)
    }
    if manifest["runner_sha256"] not in valid_hashes:
        raise ValueError("Runner hash differs from the manifest.")
    seeds = manifest["seeds"]
    if (manifest["initial"], manifest["budget"], tuple(manifest["methods"])) != (
        INITIAL,
        BUDGET,
        METHODS,
    ) or len(seeds) != len(set(seeds)):
        raise ValueError("Unexpected campaign protocol.")
    pool = load_pool("slump", data_dir)
    expected = {(method, seed) for method in METHODS for seed in seeds}
    records = {}
    for line in (campaign / "trials.jsonl").read_text().splitlines():
        row = json.loads(line)
        method, seed = key = row["method"], row["seed"]
        if key not in expected or key in records or row["status"] not in ("ok", "error"):
            raise ValueError(f"Unexpected or duplicate trial {key}.")
        history = row["history"]
        ids = [point["id"] for point in history]
        if (
            not INITIAL <= len(ids) <= BUDGET
            or (row["status"] == "ok" and len(ids) != BUDGET)
            or (row["status"] == "error" and not row.get("error"))
            or any(type(index) is not int or not 0 <= index < len(pool.x) for index in ids)
            or len(ids) != len(set(ids))
            or ids[:INITIAL] != initial_ids(len(pool.x), seed)
        ):
            raise ValueError(f"Invalid evaluation history for {key}.")
        has_pass = False
        for step, point in enumerate(history):
            y = pool.y[point["id"]]
            if step < INITIAL:
                policies = ("initial",)
            elif method == "random":
                policies = ("random",)
            elif not has_pass:
                policies = ("feasibility",)
            elif method == "random_forest":
                policies = ("improvement", "zero_probability_fallback")
            else:
                policies = ("improvement",)
            if (
                point["objective"] != y[0].item()
                or point["passed"] is not bool(pool.feasible(y))
                or point["policy"] not in policies
            ):
                raise ValueError(f"Invalid observation or policy for {key}.")
            has_pass |= point["passed"]
        records[key] = row
    if records.keys() != expected:
        raise ValueError("Missing scheduled trials.")
    return records, pool.y[pool.feasible(pool.y), 0].max().item()


def metrics(history, optimum):
    feasible = [point["objective"] for point in history if point["passed"]]
    adaptive = history[INITIAL:]
    return {
        "found_feasible": float(bool(feasible)),
        "violation_rate": sum(not point["passed"] for point in adaptive) / len(adaptive)
        if adaptive
        else None,
        "feasible_regret_mpa": optimum - max(feasible) if feasible else None,
    }


def summarize(records, optimum):
    summary, curves, paired = [], [], []
    final = {}
    for method in METHODS:
        scheduled = {seed: row for (name, seed), row in records.items() if name == method}
        completed = {
            seed: row["history"] for seed, row in scheduled.items() if row["status"] == "ok"
        }
        for budget in range(INITIAL, BUDGET + 1):
            estimates = {
                seed: metrics(history[:budget], optimum) for seed, history in completed.items()
            }
            for metric in metrics([], optimum):
                values = [row[metric] for row in estimates.values() if row[metric] is not None]
                stats = dict(
                    method=method,
                    metric=metric,
                    completed=len(completed),
                    measured=len(values),
                    **distribution(values),
                )
                curves.append(dict(evaluations=budget, **stats))
                if budget == BUDGET:
                    summary.append(dict(planned=len(scheduled), **stats))
        final[method] = estimates

    contrasts = (
        ("binary_gp", "random"),
        ("random_forest", "random"),
        ("continuous_gp", "random"),
        ("binary_gp", "random_forest"),
        ("binary_gp", "continuous_gp"),
        ("random_forest", "continuous_gp"),
    )
    for method, reference in contrasts:
        left, right = final[method], final[reference]
        for metric in metrics([], optimum):
            delta = np.array(
                [
                    left[s][metric] - right[s][metric]
                    for s in sorted(left.keys() & right.keys())
                    if left[s][metric] is not None and right[s][metric] is not None
                ]
            )
            limits = [None, None]
            if len(delta) >= 2:
                indices = np.random.default_rng(914).integers(len(delta), size=(10_000, len(delta)))
                limits = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975]).tolist()
            paired.append(
                dict(
                    method=method,
                    reference=reference,
                    metric=metric,
                    pairs=len(delta),
                    mean_difference=delta.mean() if len(delta) else None,
                    ci95_lower=limits[0],
                    ci95_upper=limits[1],
                )
            )
    return summary, curves, paired


def draw(curves, path):
    import matplotlib.pyplot as plt

    labels = {
        "found_feasible": "Trials with a passing recipe",
        "violation_rate": "Failure rate after initial design",
        "feasible_regret_mpa": "Mean gap to best passing recipe (MPa)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for (metric, title), ax in zip(labels.items(), axes, strict=True):
        for method in METHODS:
            rows = [
                row
                for row in curves
                if row["metric"] == metric and row["method"] == method and row["measured"]
            ]
            ax.plot(
                [row["evaluations"] for row in rows],
                [row["mean"] for row in rows],
                marker="o",
                label=method.replace("_", " "),
            )
        ax.set(title=title, xlabel="Evaluated recipes")
        ax.grid(alpha=0.2)
    axes[-1].legend(fontsize=8)
    fig.savefig(path, dpi=125)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    records, optimum = load(args.campaign, args.data_dir)
    summary, curves, paired = summarize(records, optimum)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("summary", summary), ("curves", curves), ("paired", paired)):
        pd.DataFrame(rows).to_csv(args.output / f"{filename}.csv", index=False)
    draw(curves, args.output / "learning-curves.png")


if __name__ == "__main__":
    main()
