"""Validate a Phase 5 scaling campaign and compare profiles within each model."""

import argparse
import json
from pathlib import Path

import torch

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

from ..common.comparison_summary import summarize, write_csv
from . import model_methods
from .surrogate_comparison import TASKS

PRIMARY = {
    "regression": "rmse",
    "binary": "brier",
    "multiclass": "brier",
    "ordinal": "ranked_probability_score",
}
SPLITS = ("in_domain", "shifted")


def index_profile(path, manifest, profile):
    seeds = manifest["seeds"]
    expected = {
        (task, method, split, seed)
        for task in TASKS
        for method in model_methods(task)
        for split in SPLITS
        for seed in seeds
    }
    indexed = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = tuple(row[field] for field in ("task", "method", "split", "seed"))
            if key not in expected or key in indexed or row["profile"] != profile:
                raise ValueError(f"Duplicate or unexpected row in {profile}: {key}")
            for field, value in manifest["profiles"][profile].items():
                if field != "epochs" and row[field] != value:
                    raise ValueError(f"Unexpected {field} in {profile}: {key}")
            indexed[key] = row
    if indexed.keys() != expected:
        raise ValueError(f"Incomplete profile {profile}: {len(indexed)}/{len(expected)} rows")
    return indexed


def compare_profiles(profile, rows, reference):
    for task in TASKS:
        for method in model_methods(task):
            for split in SPLITS:
                meta = {"profile": profile, "task": task, "method": method, "split": split}
                metrics = [PRIMARY[task], "inference_seconds"]
                if split == "in_domain":
                    metrics.extend(("fit_seconds", "fit_peak_rss_mib", "worker_peak_rss_mib"))
                for metric in metrics:
                    selection = [
                        key
                        for key, row in rows.items()
                        if key[:3] == (task, method, split)
                        and row["status"] == reference[key]["status"] == "ok"
                        and metric in row
                        and metric in reference[key]
                    ]
                    if len(selection) < 2:
                        continue
                    first = {
                        key[-1]: torch.tensor([rows[key][metric]], dtype=torch.double)
                        for key in selection
                    }
                    second = {
                        key[-1]: torch.tensor([reference[key][metric]], dtype=torch.double)
                        for key in selection
                    }
                    delta = compare_paired_bootstrap(first, second, n_resamples=10_000).difference
                    yield {
                        **meta,
                        "metric": metric,
                        "n_pairs": len(selection),
                        "mean_difference": delta.mean.item(),
                        "ci_lower": delta.lower.item(),
                        "ci_upper": delta.upper.item(),
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads((args.campaign / "manifest.json").read_text())
    if "reference" not in manifest["profiles"]:
        parser.error("Include the reference profile in the campaign.")
    rows = {
        profile: index_profile(args.campaign / f"{profile}.jsonl", manifest, profile)
        for profile in manifest["profiles"]
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for profile in rows:
        summarize(args.campaign / f"{profile}.jsonl", args.output / profile)
    fields = (
        "profile",
        "task",
        "method",
        "split",
        "metric",
        "n_pairs",
        "mean_difference",
        "ci_lower",
        "ci_upper",
    )
    write_csv(
        args.output / "paired-profiles.csv",
        fields,
        (
            row
            for profile, index in rows.items()
            if profile != "reference"
            for row in compare_profiles(profile, index, rows["reference"])
        ),
    )


if __name__ == "__main__":
    main()
