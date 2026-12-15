"""Run and summarize paired physics-informed active learning pilots."""

import argparse
import itertools
import json
import math
from pathlib import Path

from robotorchan.benchmarks.physical_al import (
    METHODS,
    SCENARIOS,
    run_decoupled_physical_al_benchmark,
    run_physical_al_benchmark,
)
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


def summarize_decoupled_physical_al(rows: list[dict], *, seeds: list[int]) -> list[dict]:
    """Validate measurement histories and aggregate at equal realized cost."""
    expected = set(itertools.product(("coupled", "decoupled"), seeds))
    if len(rows) != len(expected) or {(r["method"], r["seed"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicate decoupled AL records.")
    for row in rows:
        history = row["history"]
        costs = row["output_costs"]
        if not history or costs != [1.0, 2.0] or row["spent"] != row["budget"]:
            raise ValueError("Invalid measurement budget.")
        if history[0]["index"] != row["initial_indices"][0] or history[0]["mask"] != [True, True]:
            raise ValueError("Invalid initial measurements.")
        measured = set()
        total = 0
        for action in history:
            index, mask = action["index"], action["mask"]
            if (
                not 0 <= index < row["num_candidates"]
                or len(mask) != 2
                or any(type(flag) is not bool for flag in mask)
                or not any(mask)
                or (row["method"] == "coupled" and not all(mask))
            ):
                raise ValueError("Invalid measurement action.")
            selected = {(index, j) for j, flag in enumerate(mask) if flag}
            if measured & selected:
                raise ValueError("Repeated output measurement.")
            measured.update(selected)
            cost = sum(cost for cost, flag in zip(costs, mask, strict=True) if flag)
            if cost != action["cost"]:
                raise ValueError("Incorrect action cost.")
            total += cost
        if total != row["spent"]:
            raise ValueError("Measurement costs do not match total expenditure.")
        for metric in ("prediction_rmse", "uncertainty", "seconds"):
            if not math.isfinite(row[metric]) or row[metric] < 0:
                raise ValueError("Invalid metric.")
    return summarize_physical_bo(
        rows,
        reference_method="coupled",
        metrics=("prediction_rmse", "uncertainty", "seconds"),
        paired_fields=("initial_indices", "budget", "spent", "num_candidates", "output_costs"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--num-candidates", type=int, default=21)
    parser.add_argument("--decoupled-budget", type=int, default=12)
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
    decoupled = [
        row
        for seed in args.seeds
        for row in run_decoupled_physical_al_benchmark(
            seed=seed, budget=args.decoupled_budget, num_candidates=args.num_candidates
        )
    ]
    paired = summarize_decoupled_physical_al(decoupled, seeds=args.seeds)
    (args.output / "decoupled_trials.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in decoupled), encoding="utf-8"
    )
    (args.output / "decoupled_summary.json").write_text(
        json.dumps(paired, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Verified {len(decoupled)} equal-cost decoupled physics AL records")
    print(json.dumps(paired, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
