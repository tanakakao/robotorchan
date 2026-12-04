"""Audit the published real-data trial coverage and generate its case inventory."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

GROUPS = (".", "extended", "materials", "learning", "cost")
FIELDS = (
    "case",
    "scenario",
    "artifact_group",
    "budget_unit",
    "initial_budget",
    "total_budget",
    "methods",
    "seeds",
    "planned",
    "completed",
    "failed",
    "warned_trials",
    "source_commit",
)


def read_manifest(folder):
    with (folder / "manifest.json").open() as stream:
        return json.load(stream)


def configurations(group, manifest):
    if group == "cost":
        for scenario, costs in manifest["costs"].items():
            yield (
                "titanium_partial",
                scenario,
                "trials",
                "cost_units",
                manifest["initial"] * sum(costs),
                manifest["full_equivalents"] * sum(costs),
                manifest["methods"],
            )
    elif group == "learning":
        for case, settings in manifest["settings"].items():
            yield (
                case,
                "",
                case,
                "labels" if case == "steel" else "evaluations",
                settings["initial"],
                settings["budget"],
                manifest["methods"][case],
            )
    else:
        for case in manifest["cases"]:
            methods = manifest["methods"]
            yield (
                case,
                "",
                case,
                "evaluations",
                manifest["initial"],
                manifest["budget"],
                methods[case] if isinstance(methods, dict) else methods,
            )


def index_trials(folder):
    trials = {}
    for path in sorted(folder.glob("*.jsonl")):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                name = row["scenario"] if path.stem == "trials" else row["case"]
                if (path.stem != "trials" and name != path.stem) or row["status"] not in {
                    "ok",
                    "error",
                }:
                    raise ValueError(f"Invalid case or status in {path}.")
                key = name, row["method"], row["seed"]
                if key in trials:
                    raise ValueError(f"Duplicate trial {key} in {path}.")
                trials[key] = row
    return trials


def inventory(root):
    entries = []
    for group in GROUPS:
        folder = root / group
        manifest = read_manifest(folder)
        seeds = manifest["seeds"]
        if (
            not seeds
            or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int for seed in seeds)
        ):
            raise ValueError(f"Invalid seed list in {folder}.")
        trials = index_trials(folder)
        expected_summary = {}
        for case, scenario, name, unit, initial, total, methods in configurations(group, manifest):
            statuses = Counter()
            warned = 0
            label = scenario or name
            if not methods or len(methods) != len(set(methods)):
                raise ValueError(f"Invalid method roster in {folder} for {label}.")
            for method in methods:
                counts = Counter()
                for seed in seeds:
                    key = label, method, seed
                    row = trials.pop(key, None)
                    if row is None:
                        raise ValueError(f"Missing trial {key} in {folder}.")
                    counts[row["status"]] += 1
                    warned += bool(row.get("warnings", row.get("warning_types")))
                    if row["status"] == "ok":
                        if unit == "cost_units":
                            used = row["history"][-1]["spent"]
                        elif group == "learning":
                            used = row["stages"][-1]["evaluations"]
                        else:
                            used = len(row["history"])
                        if used != total:
                            raise ValueError(f"Incorrect final budget for {key} in {folder}.")
                expected_summary[label, method] = len(seeds), counts["ok"]
                statuses.update(counts)
            entries.append(
                dict(
                    case=case,
                    scenario=scenario,
                    artifact_group=group,
                    budget_unit=unit,
                    initial_budget=initial,
                    total_budget=total,
                    methods=len(methods),
                    seeds=len(seeds),
                    planned=len(seeds) * len(methods),
                    completed=statuses["ok"],
                    failed=statuses["error"],
                    warned_trials=warned,
                    source_commit=manifest["commit"],
                )
            )
        if trials:
            raise ValueError(f"Unexpected trials in {folder}: {sorted(trials)}.")
        observed_keys = set()
        observed_metrics = set()
        with (folder / "summary.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row.get("scenario") or row["case"], row["method"]
                metric_key = (*key, row["metric"])
                if not row["metric"] or metric_key in observed_metrics:
                    raise ValueError(
                        f"Missing or duplicate summary metric {metric_key} in {folder}."
                    )
                observed_metrics.add(metric_key)
                observed_keys.add(key)
                planned, completed = int(row["planned"]), int(row["completed"])
                if (planned, completed) != expected_summary.get(key):
                    raise ValueError(f"Summary count differs from the logs for {key} in {folder}.")
                if "values" in row and not 0 <= int(row["values"]) <= completed:
                    raise ValueError(f"Invalid metric sample count for {metric_key} in {folder}.")
        if observed_keys != expected_summary.keys():
            raise ValueError(f"Summary roster differs from the manifest in {folder}.")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1] / "results" / "case_studies",
    )
    args = parser.parse_args()
    entries = inventory(args.results)
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries)


if __name__ == "__main__":
    main()
