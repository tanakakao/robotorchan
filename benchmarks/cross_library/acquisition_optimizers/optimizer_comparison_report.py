"""Validate optimizer campaigns and report feasibility and acquisition scores."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from ..common.comparison_summary import summarize, write_csv


def report(campaign, target):
    manifest = json.loads((campaign / "manifest.json").read_text())
    source = campaign / "results.jsonl"
    expected = {
        (case, q, method, seed)
        for case in manifest["cases"]
        for q in manifest["q"]
        for method in manifest["methods"][case]
        for seed in manifest["seeds"]
    }
    seen = set()
    counts = defaultdict(Counter)
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = tuple(row[k] for k in ("case", "q", "method", "seed"))
            if key not in expected or key in seen:
                raise ValueError(f"Duplicate or unexpected result for {key}.")
            seen.add(key)
            status = row["status"]
            if status not in {"ok", "infeasible", "optimizer_error"}:
                raise ValueError(f"Unknown status {status}.")
            if status == "ok" and row.get("feasible") != 1:
                raise ValueError(f"Successful result has no feasible batch for {key}.")
            counts[key[:-1]][status] += 1
    if seen != expected:
        raise ValueError(f"Expected {len(expected)} rows, got {len(seen)}.")
    summarize(source, target)
    fields = ("case", "q", "method", "planned", "feasible_scored", "infeasible", "errors")
    write_csv(
        target / "feasibility.csv",
        fields,
        (
            dict(
                case=case,
                q=q,
                method=method,
                planned=len(manifest["seeds"]),
                feasible_scored=group["ok"],
                infeasible=group["infeasible"],
                errors=group["optimizer_error"],
            )
            for (case, q, method), group in sorted(counts.items())
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report(args.campaign, args.output)


if __name__ == "__main__":
    main()
