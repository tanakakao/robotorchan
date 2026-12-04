"""Summarize paid safety outcomes, early stops and best safe observations."""

import argparse
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

import torch

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

from ..common.comparison_summary import write_csv


def summarize(campaign, output):
    manifest = json.loads((campaign / "manifest.json").read_text())
    expected = {
        (q, method, seed)
        for q in manifest["q"]
        for method in manifest["methods"]
        for seed in manifest["seeds"]
    }
    counts = defaultdict(Counter)
    complete = defaultdict(dict)
    seen = set()
    baseline = -((max(manifest["initial_x"]) - 0.8) ** 2)
    for line in (campaign / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        q, method, seed = key = tuple(row[field] for field in ("q", "method", "seed"))
        if key in seen or key not in expected:
            raise ValueError(f"Invalid or duplicate record for {key}.")
        seen.add(key)
        status = row["status"]
        if status not in {"ok", "stopped", "error"}:
            raise ValueError(f"Unexpected status for {key}.")
        group = counts[q, method]
        group[status] += 1
        if status == "error":
            continue
        n = q * len(row["history"])
        budget = manifest["proposal_budget"]
        if (status == "ok" and n != budget) or (status == "stopped" and n >= budget):
            raise ValueError(f"Invalid proposal count for {key}.")
        best = row["initial_best"]
        if best != baseline:
            raise ValueError(f"Mismatched initial safe incumbent for {key}.")
        unsafe = 0
        for step in row["history"]:
            values = step["candidates"], step["objectives"], step["constraints"]
            if not all(len(v) == q and all(isfinite(x) for x in v) for v in values):
                raise ValueError(f"Invalid observation batch for {key}.")
            if not all(0 <= x <= 1 for x in step["candidates"]):
                raise ValueError(f"Candidate outside bounds for {key}.")
            for y, g in zip(step["objectives"], step["constraints"], strict=True):
                if g <= 0:
                    best = max(best, y)
                else:
                    unsafe += 1
            if step["best_safe_objective"] != best:
                raise ValueError(f"Invalid safe incumbent for {key}.")
            group["evaluated_points"] += q
        group["unsafe_points"] += unsafe
        if status == "ok":
            complete[q, method][seed] = (unsafe / n, best)
    if seen != expected:
        raise ValueError("Campaign is incomplete.")

    fields = (
        "q",
        "method",
        "planned",
        "completed",
        "stopped",
        "errors",
        "evaluated_points",
        "unsafe_points",
        "unsafe_fraction",
        "median_best_safe_objective",
    )
    rows = []
    for (q, method), group in sorted(counts.items()):
        measured = group["evaluated_points"]
        values = [best for _, best in complete[q, method].values()]
        rows.append(
            dict(
                q=q,
                method=method,
                planned=len(manifest["seeds"]),
                completed=group["ok"],
                stopped=group["stopped"],
                errors=group["error"],
                evaluated_points=measured,
                unsafe_points=group["unsafe_points"],
                unsafe_fraction=group["unsafe_points"] / measured if measured else None,
                median_best_safe_objective=median(values) if values else None,
            )
        )
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "summary.csv", fields, rows)

    reference_method = "posterior_mean_filter"
    pairs = []
    for (q, method), results in sorted(complete.items()):
        if method == reference_method:
            continue
        baseline = complete.get((q, reference_method), {})
        common = sorted(results.keys() & baseline.keys())
        if len(common) < 2:
            continue
        for index, metric in enumerate(("unsafe_fraction", "best_safe_objective")):
            lhs = {s: torch.tensor([results[s][index]], dtype=torch.double) for s in common}
            rhs = {s: torch.tensor([baseline[s][index]], dtype=torch.double) for s in common}
            d = compare_paired_bootstrap(lhs, rhs, n_resamples=10_000).difference
            pairs.append(
                dict(
                    q=q,
                    method=method,
                    reference=reference_method,
                    metric=metric,
                    pairs=len(common),
                    mean_delta=d.mean.item(),
                    lower=d.lower.item(),
                    upper=d.upper.item(),
                )
            )
    write_csv(
        output / "paired.csv",
        ("q", "method", "reference", "metric", "pairs", "mean_delta", "lower", "upper"),
        pairs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    summarize(args.campaign, args.output)


if __name__ == "__main__":
    main()
