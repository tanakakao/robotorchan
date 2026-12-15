"""Run paired physical MFBO trials and persist budget-aware results."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

from robotorchan.benchmarks.physical_bo_report import summarize_physical_bo
from robotorchan.benchmarks.physical_mfbo import METHODS, SCENARIOS, run_physical_mfbo


def summarize_physical_mfbo(rows: list[dict]) -> list[dict]:
    """Compare target regret, realized cost and wall time against ordinary MF-KG."""
    return summarize_physical_bo(
        rows,
        reference_method="mfkg",
        metrics=("recommendation_regret", "spent", "seconds"),
        paired_fields=("initial_indices", "budget", "grid_size", "fantasies"),
    )


def validate_physical_mfbo(rows: list[dict], seeds: list[int]) -> None:
    """Reject incomplete, duplicated or invalid budget-matched trials."""
    expected = set(product(SCENARIOS, METHODS, seeds))
    if (
        len(rows) != len(expected)
        or {(r["scenario"], r["method"], r["seed"]) for r in rows} != expected
    ):
        raise ValueError("Missing or duplicate MFBO trial.")
    for row in rows:
        indices = set(row["initial_indices"])
        grid_size = row["grid_size"]
        spent = 0
        for event in row["trace"]:
            index = event["index"]
            cost = 5 if index % 2 else 2
            if index in indices or not 0 <= index < 2 * grid_size or event["cost"] != cost:
                raise ValueError("Invalid MFBO evaluation.")
            indices.add(index)
            spent += cost
            if event["spent"] != spent or spent > row["budget"]:
                raise ValueError("Invalid MFBO budget trace.")
        if spent != row["spent"] or any(
            (5 if index % 2 else 2) <= row["budget"] - spent
            for index in range(2 * grid_size)
            if index not in indices
        ):
            raise ValueError("Invalid MFBO stopping condition.")
        point, fidelity = row["target_recommendation"]
        if not 0 <= point <= 1 or fidelity != 1:
            raise ValueError("Invalid target recommendation.")
        for metric in ("recommendation_regret", "seconds"):
            if not math.isfinite(row[metric]) or row[metric] < 0:
                raise ValueError(f"Invalid MFBO metric: {metric}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--grid-size", type=int, default=9)
    parser.add_argument("--fantasies", type=int, default=4)
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Require at least two distinct seeds.")
    rows = [
        row
        for scenario in SCENARIOS
        for seed in args.seeds
        for row in run_physical_mfbo(
            scenario=scenario,
            seed=seed,
            budget=args.budget,
            grid_size=args.grid_size,
            fantasies=args.fantasies,
        )
    ]
    validate_physical_mfbo(rows, args.seeds)
    summary = summarize_physical_mfbo(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "trials.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Verified {len(rows)} paired MFBO trials")
    print((args.output / "summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
