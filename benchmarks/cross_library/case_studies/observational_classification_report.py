"""Verify practical label histories and render paired classification results."""

import argparse
import hashlib
import json
from collections import Counter
from math import isfinite
from pathlib import Path

import numpy as np

from ..common.comparison_summary import distribution, write_csv
from .observational_classification import BATCH, INITIAL_PER_CLASS, METHODS, ROUNDS, TASKS, load

METRICS = {
    "wine": ("ranked_probability_score", "ordinal_mae", "log_loss"),
    "rice": ("auroc", "brier", "balanced_accuracy"),
}
CONTRASTS = (
    ("gp_entropy", "gp_random"),
    ("logistic_entropy", "logistic_random"),
    ("gp_entropy", "logistic_entropy"),
)
LABELS = {
    "gp_random": "GP / random",
    "gp_entropy": "GP / entropy",
    "logistic_random": "Logistic / random",
    "logistic_entropy": "Logistic / entropy",
}


def read_trials(campaign, data_dir):
    manifest = json.loads((campaign / "manifest.json").read_text())
    runner = Path(__file__).with_name("observational_classification.py")
    runner_bytes = runner.read_bytes()
    # Reconstruct the exact pre-migration import block, retaining the runner body.
    previous = runner_bytes.replace(
        (
            b"from threadpoolctl import threadpool_limits\n"
            b"\n"
            b"from robotorchan.acquisition.active_learning.classification "
            b"import PredictiveEntropy\n"
            b"\n"
            b"from ..surrogates import classification_metrics, fit_classification_gp\n"
        ),
        (
            b"from surrogates import classification_metrics, fit_classification_gp\n"
            b"from threadpoolctl import threadpool_limits\n"
            b"\n"
            b"from robotorchan.acquisition.active_learning.classification "
            b"import PredictiveEntropy\n"
        ),
        1,
    )
    valid_hashes = {hashlib.sha256(data).hexdigest() for data in (runner_bytes, previous)}
    if manifest["runner_sha256"] not in valid_hashes:
        raise ValueError("Runner and manifest hashes differ.")
    seeds = manifest["seeds"]
    expected = {(case, method, seed) for case in TASKS for method in METHODS for seed in seeds}
    trials = {}
    pools = {}
    starts = {}
    for case in TASKS:
        _, y, pool, _ = load(case, data_dir)
        pools[case] = set(pool.tolist()), y
    with (campaign / "trials.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            case, _, seed = key = row["case"], row["method"], row["seed"]
            if key not in expected or key in trials or row["status"] not in {"ok", "error"}:
                raise ValueError(f"Unexpected or duplicate trial {key}.")
            stages = row["stages"]
            if len(stages) > ROUNDS + 1 or (row["status"] == "ok" and len(stages) != ROUNDS + 1):
                raise ValueError(f"Incorrect trial length for {key}.")
            if row["status"] == "error" and not row.get("error"):
                raise ValueError(f"No error detail for {key}.")
            pool, y = pools[case]
            seen = set()
            for i, stage in enumerate(stages):
                ids = stage["new_ids"]
                count = INITIAL_PER_CLASS * y.unique().numel() if i == 0 else BATCH
                if (
                    len(ids) != count
                    or len(set(ids)) != count
                    or any(type(j) is not int or j not in pool or j in seen for j in ids)
                    or stage["labels"] != len(seen) + count
                    or any(not isfinite(stage["metrics"][m]) for m in METRICS[case])
                ):
                    raise ValueError(f"Invalid label history or metric for {key}.")
                seen.update(ids)
                if i == 0:
                    classes = Counter(y[ids].tolist())
                    if set(classes) != set(y.unique().tolist()) or set(classes.values()) != {
                        INITIAL_PER_CLASS
                    }:
                        raise ValueError(f"Unbalanced initial labels in {key}.")
                    if starts.setdefault((case, seed), ids) != ids:
                        raise ValueError(f"Initial IDs differ within seed for {key}.")
            trials[key] = row
    if trials.keys() != expected:
        raise ValueError("Trial archive is missing scheduled records.")
    return seeds, trials


def summarize(seeds, trials):
    summary, curves, paired = [], [], []
    for case, metrics in METRICS.items():
        final = {}
        for method in METHODS:
            complete = {
                seed: trials[case, method, seed]["stages"]
                for seed in seeds
                if trials[case, method, seed]["status"] == "ok"
            }
            final[method] = {seed: stages[-1]["metrics"] for seed, stages in complete.items()}
            for metric in metrics:
                summary.append(
                    dict(
                        case=case,
                        method=method,
                        metric=metric,
                        planned=len(seeds),
                        completed=len(complete),
                        **distribution([values[metric] for values in final[method].values()]),
                    )
                )
                for i in range(ROUNDS + 1):
                    if complete:
                        curves.append(
                            dict(
                                case=case,
                                method=method,
                                metric=metric,
                                labels=next(iter(complete.values()))[i]["labels"],
                                completed=len(complete),
                                **distribution(
                                    [stages[i]["metrics"][metric] for stages in complete.values()]
                                ),
                            )
                        )
        for method, baseline in CONTRASTS:
            left, right = final[method], final[baseline]
            common = sorted(left.keys() & right.keys())
            if len(common) < 2:
                continue
            indices = np.random.default_rng(914).integers(len(common), size=(10_000, len(common)))
            for metric in metrics:
                diff = np.array([left[s][metric] - right[s][metric] for s in common])
                lower, upper = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
                paired.append(
                    dict(
                        case=case,
                        method=method,
                        baseline=baseline,
                        metric=metric,
                        pairs=len(common),
                        mean_difference=diff.mean(),
                        ci95_lower=lower,
                        ci95_upper=upper,
                    )
                )
    return summary, curves, paired


def draw(curves, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    panels = (
        ("wine", "ranked_probability_score", "Wine / ranked probability score"),
        ("wine", "ordinal_mae", "Wine / ordinal MAE"),
        ("rice", "auroc", "Rice / AUROC"),
        ("rice", "brier", "Rice / Brier score"),
    )
    for ax, (case, metric, title) in zip(axes.flat, panels, strict=True):
        for method in METHODS:
            rows = [
                r for r in curves if (r["case"], r["metric"], r["method"]) == (case, metric, method)
            ]
            if rows:
                x = [r["labels"] for r in rows]
                ax.plot(x, [r["median"] for r in rows], label=LABELS[method], marker="o")
                ax.fill_between(x, [r["p25"] for r in rows], [r["p75"] for r in rows], alpha=0.12)
        ax.set(title=title, xlabel="Acquired labels")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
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
    seeds, trials = read_trials(args.campaign, args.data_dir)
    summary, curves, paired = summarize(seeds, trials)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("summary", summary), ("curves", curves), ("paired", paired)):
        if rows:
            write_csv(args.output / f"{name}.csv", list(rows[0]), rows)
    draw(curves, args.output / "learning-curves.png")


if __name__ == "__main__":
    main()
