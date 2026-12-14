"""Run paired physical BO experiments and persist raw and aggregate results."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from robotorchan.benchmarks.physical_bo import METHODS, SCENARIOS, run_physical_bo_benchmark

METRICS = ("simple_regret", "cumulative_regret", "seconds")


def summarize_physical_bo(
    rows: list[dict],
    *,
    reference_method: str = "bo",
    metrics: tuple[str, ...] = METRICS,
    paired_fields: tuple[str, ...] = (
        "initial_indices",
        "rounds",
        "num_candidates",
        "fit_steps",
        "noise_std",
    ),
) -> list[dict]:
    """Summarize paired differences against a named reference within each scenario."""
    groups = {}
    for row in rows:
        key = (row["scenario"], row["method"])
        group = groups.setdefault(key, {})
        if row["seed"] in group:
            raise ValueError("Duplicate scenario, method and seed.")
        group[row["seed"]] = row
    summary = []
    for (scenario, method), group in sorted(groups.items()):
        baseline = groups.get((scenario, reference_method), {})
        if group.keys() != baseline.keys():
            raise ValueError("Every method must have the same seeds as the reference.")
        for seed, row in group.items():
            reference = baseline[seed]
            for field in paired_fields:
                if row[field] != reference[field]:
                    raise ValueError(f"Unpaired benchmark setting: {field}")
        statistics = {}
        for metric in metrics:
            values = [group[seed][metric] for seed in sorted(group)]
            delta = [group[seed][metric] - baseline[seed][metric] for seed in sorted(group)]
            statistics[metric] = {
                "mean": mean(values),
                "sd": stdev(values) if len(values) > 1 else None,
                "paired_mean_delta": mean(delta),
                "paired_sd_delta": stdev(delta) if len(delta) > 1 else None,
            }
        summary.append(
            {
                "scenario": scenario,
                "method": method,
                "n_seeds": len(group),
                "metrics": statistics,
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--scenarios", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--num-candidates", type=int, default=41)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--fit-steps", type=int, default=0)
    args = parser.parse_args()
    rows = [
        row
        for scenario in args.scenarios
        for seed in args.seeds
        for row in run_physical_bo_benchmark(
            scenario=scenario,
            seed=seed,
            rounds=args.rounds,
            num_candidates=args.num_candidates,
            num_samples=args.num_samples,
            fit_steps=args.fit_steps,
            methods=METHODS,
        )
    ]
    summary = summarize_physical_bo(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "trials.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
