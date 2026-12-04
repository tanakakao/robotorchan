"""Summarize Phase 5 metrics and bootstrap seed-paired differences."""

import argparse
import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import stdev

import torch

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

METRICS = (
    "rmse",
    "mae",
    "nlpd",
    "coverage_95",
    "mean_interval_width",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "log_loss",
    "brier",
    "ece",
    "auroc",
    "auprc",
    "ordinal_mae",
    "ranked_probability_score",
    "quadratic_weighted_kappa",
    "acquisition_value",
    "evaluations",
    "point_evaluations",
    "fit_seconds",
    "inference_seconds",
    "optimization_seconds",
    "pre_fit_peak_rss_mib",
    "fit_peak_rss_mib",
    "worker_peak_rss_mib",
)


def distribution(values):
    if not values:
        return dict(mean=None, sd=None, p25=None, median=None, p75=None)
    data = torch.tensor(values, dtype=torch.double)
    if not data.isfinite().all():
        raise ValueError("Nonfinite metric.")
    lo, median, hi = torch.quantile(data, data.new_tensor([0.25, 0.5, 0.75])).tolist()
    return dict(
        mean=data.mean().item(),
        sd=stdev(values) if len(values) > 1 else None,
        p25=lo,
        median=median,
        p75=hi,
    )


def write_csv(path, fields, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(results, output):
    groups = defaultdict(dict)
    with results.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["suite"], row["task"], row.get("split", ""), row["method"]
            seed = row["seed"]
            if seed in groups[key]:
                raise ValueError(f"Duplicate result for {key}, seed {seed}")
            groups[key][seed] = row

    output.mkdir(parents=True, exist_ok=False)
    key_names = ("suite", "task", "split", "method")
    outcomes, summaries, paired = [], [], []
    for key, records in sorted(groups.items()):
        suite, task, split, method = key
        meta = dict(zip(key_names, key, strict=True))
        success = {seed: row for seed, row in records.items() if row["status"] == "ok"}
        outcomes.append({**meta, "recorded": len(records), "successful": len(success)})
        reference = "botorch" if suite == "optimizer" else "robotorchan_gp"
        ref = groups.get((suite, task, split, reference), {})
        for metric in METRICS:
            values = {seed: row[metric] for seed, row in success.items() if metric in row}
            if not values:
                continue
            if not all(isfinite(value) for value in values.values()):
                raise ValueError(f"Non-finite {metric} for {key}")
            vector = torch.tensor(list(values.values()), dtype=torch.double)
            q1, median, q3 = torch.quantile(vector, vector.new_tensor([0.25, 0.5, 0.75]))
            summaries.append(
                {
                    **meta,
                    "metric": metric,
                    "n": len(values),
                    "mean": vector.mean().item(),
                    "sd": vector.std().item() if len(values) >= 2 else None,
                    "p25": q1.item(),
                    "median": median.item(),
                    "p75": q3.item(),
                }
            )
            if method == reference:
                continue
            ids = sorted(
                seed
                for seed in values
                if seed in ref
                and ref[seed]["status"] == "ok"
                and metric in ref[seed]
                and isfinite(ref[seed][metric])
            )
            if len(ids) < 2:
                continue
            first = {seed: vector.new_tensor([values[seed]]) for seed in ids}
            second = {seed: vector.new_tensor([ref[seed][metric]]) for seed in ids}
            delta = compare_paired_bootstrap(first, second, n_resamples=10_000).difference
            paired.append(
                {
                    **meta,
                    "metric": metric,
                    "reference": reference,
                    "n_pairs": len(ids),
                    "mean_difference": delta.mean.item(),
                    "ci_lower": delta.lower.item(),
                    "ci_upper": delta.upper.item(),
                }
            )

    write_csv(output / "outcomes.csv", (*key_names, "recorded", "successful"), outcomes)
    write_csv(
        output / "summary.csv",
        (*key_names, "metric", "n", "mean", "sd", "p25", "median", "p75"),
        summaries,
    )
    write_csv(
        output / "paired.csv",
        (*key_names, "metric", "reference", "n_pairs", "mean_difference", "ci_lower", "ci_upper"),
        paired,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    summarize(args.results, args.output)


if __name__ == "__main__":
    main()
