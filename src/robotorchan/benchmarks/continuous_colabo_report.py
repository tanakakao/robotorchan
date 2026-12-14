"""Execute and aggregate paired continuous ColaBO trials."""

import argparse
import json
from pathlib import Path

from robotorchan.benchmarks.continuous_colabo import SCENARIOS, run_continuous_colabo
from robotorchan.benchmarks.physical_bo_report import summarize_physical_bo


def summarize_continuous_colabo(rows: list[dict]) -> list[dict]:
    return summarize_physical_bo(
        rows, paired_fields=("initial_points", "rounds", "num_samples")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=16)
    args = parser.parse_args()
    rows = [
        row
        for scenario in SCENARIOS
        for seed in args.seeds
        for row in run_continuous_colabo(
            scenario=scenario, seed=seed, rounds=args.rounds, num_samples=args.num_samples
        )
    ]
    summary = summarize_continuous_colabo(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "trials.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
