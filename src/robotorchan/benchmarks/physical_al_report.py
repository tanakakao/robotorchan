"""Run and summarize paired physics-informed active learning pilots."""

import argparse
import itertools
import json
import math
from pathlib import Path

from robotorchan.benchmarks.physical_al import METHODS, SCENARIOS, run_physical_al_benchmark
from robotorchan.benchmarks.physical_bo_report import summarize_physical_bo

METRICS = ("target_error", "uncertainty", "prediction_rmse", "seconds")
PAIRED_FIELDS = ("initial_indices", "rounds", "num_candidates", "noise_std")


def summarize_physical_al(rows: list[dict], *, seeds: list[int]) -> list[dict]:
    """Validate coverage and complete learning curves before paired aggregation."""
    expected = set(itertools.product(SCENARIOS, METHODS, seeds))
    actual = {(r["scenario"], r["method"], r["seed"]) for r in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Incomplete or duplicate physics AL records.")
    for row in rows:
        n = row["rounds"] + 1
        indices = row["selected_indices"]
        curve = row["trajectory"]
        if (
            len(indices) != n
            or len(set(indices)) != n
            or any(not 0 <= i < row["num_candidates"] for i in indices)
            or indices[:1] != row["initial_indices"]
            or [point["observations"] for point in curve] != list(range(1, n + 1))
        ):
            raise ValueError("Invalid experiment history.")
        for point in curve:
            for metric in METRICS[:-1]:
                value = point[metric]
                if not math.isfinite(value) or value < -1e-12:
                    raise ValueError("Invalid learning curve metric.")
                if (
                    row["scenario"] == "equation_structure"
                    and metric == "target_error"
                    and value > 1
                ):
                    raise ValueError("Invalid posterior model probability.")
        for metric in METRICS[:-1]:
            if row[metric] != curve[-1][metric]:
                raise ValueError("Final metrics must match the learning curve.")
        if not math.isfinite(row["seconds"]) or row["seconds"] < 0:
            raise ValueError("Invalid elapsed time.")
    return summarize_physical_bo(
        rows, reference_method="random", metrics=METRICS, paired_fields=PAIRED_FIELDS
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--num-candidates", type=int, default=21)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct.")
    rows = [
        row
        for scenario in SCENARIOS
        for seed in args.seeds
        for row in run_physical_al_benchmark(
            scenario=scenario,
            seed=seed,
            rounds=args.rounds,
            num_candidates=args.num_candidates,
        )
    ]
    summary = summarize_physical_al(rows, seeds=args.seeds)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "trials.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Verified {len(rows)} physics AL records")


if __name__ == "__main__":
    main()
