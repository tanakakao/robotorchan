"""Run paired dynamic physics BO trials at multiple observation delays."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

from robotorchan.benchmarks.physical_bo_report import summarize_physical_bo
from robotorchan.benchmarks.physical_dynamic_bo import METHODS, SCENARIOS, run_physical_dynamic_bo


def summarize_physical_dynamic_bo(rows: list[dict]) -> list[dict]:
    """Keep observation-delay conditions separate in paired comparisons."""
    result = []
    for delay in sorted({row["delay"] for row in rows}):
        subset = [row for row in rows if row["delay"] == delay]
        summary = summarize_physical_bo(
            subset,
            reference_method="dynamic_bo",
            metrics=("cumulative_regret", "mean_dynamic_regret", "final_dynamic_regret", "seconds"),
            paired_fields=("initial_points", "decision_times", "rounds", "num_candidates", "delay"),
        )
        result.extend(dict(row, delay=delay) for row in summary)
    return result


def validate_physical_dynamic_bo(rows: list[dict], seeds: list[int], delays: list[float]) -> None:
    """Validate complete trial coverage, causal history and regret accounting."""
    expected = set(product(SCENARIOS, METHODS, seeds, delays))
    actual = {(r["scenario"], r["method"], r["seed"], r["delay"]) for r in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Missing or duplicate dynamic BO trial.")
    for row in rows:
        times = row["decision_times"]
        points = row["selected_points"]
        regrets = row["instantaneous_regret"]
        rounds = row["rounds"]
        delay = row["delay"]
        if not len(times) == len(points) == len(regrets) == rounds:
            raise ValueError("Invalid dynamic BO evaluation budget.")
        expected_counts = [
            len(row["initial_points"]) + sum(t + delay <= clock for t in times[:i])
            for i, clock in enumerate(times)
        ]
        if row["available_counts"] != expected_counts:
            raise ValueError("Invalid delayed observation history.")
        if any(p[0] != t or not 0 <= p[1] <= 1 for p, t in zip(points, times, strict=True)):
            raise ValueError("Invalid dynamic BO decision.")
        if any(not math.isfinite(v) or v < 0 for v in regrets):
            raise ValueError("Invalid instantaneous regret.")
        if (
            row["cumulative_regret"] != sum(regrets)
            or row["mean_dynamic_regret"] != sum(regrets) / rounds
            or row["final_dynamic_regret"] != regrets[-1]
            or not math.isfinite(row["seconds"])
            or row["seconds"] < 0
        ):
            raise ValueError("Invalid dynamic BO metrics.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--delays", type=float, nargs="+", default=[0.0, 0.3])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--num-candidates", type=int, default=21)
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Require at least two distinct seeds.")
    if len(set(args.delays)) != len(args.delays):
        parser.error("Require distinct delays.")
    rows = [
        row
        for delay, scenario, seed in product(args.delays, SCENARIOS, args.seeds)
        for row in run_physical_dynamic_bo(
            scenario=scenario,
            seed=seed,
            rounds=args.rounds,
            num_candidates=args.num_candidates,
            delay=delay,
        )
    ]
    validate_physical_dynamic_bo(rows, args.seeds, args.delays)
    summary = summarize_physical_dynamic_bo(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "trials.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Verified {len(rows)} paired dynamic BO trials")
    print((args.output / "summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
