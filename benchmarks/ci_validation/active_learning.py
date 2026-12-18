import csv
import json
import math
import statistics
from pathlib import Path

from robotorchan.benchmarks.temporal import al as temporal_al
from robotorchan.benchmarks.temporal import classification_al as temporal_classification_al
from robotorchan.benchmarks.temporal import level_set as temporal_level_set
from robotorchan.benchmarks.temporal.al_sweep import (
    METRICS,
    run_temporal_al_sweep,
    summarize_temporal_al_sweep,
)

root = Path("temporal-output")
configurations = (
    [
        (
            "regression",
            {
                "scenario": scenario,
                "methods": temporal_al.METHODS,
                "num_candidates": 16,
                "fit_steps": 3,
            },
        )
        for scenario in temporal_al.SCENARIOS
    ]
    + [
        (
            "classification",
            {
                "family": family,
                "methods": temporal_classification_al.METHODS,
                "num_candidates": 8,
                "epochs": 5,
                "num_samples": 16,
            },
        )
        for family in ("binary", "multiclass", "ordinal")
    ]
    + [
        (
            "level_set",
            {
                "methods": temporal_level_set.METHODS,
                "num_candidates": 16,
                "fit_steps": 3,
                "grid_size": 9,
            },
        )
    ]
)
common = {"budgets": (2, 4), "delays": (0.0, 0.3), "seeds": (10, 11, 12), "q": 1}
(root / "manifest.json").write_text(
    json.dumps({"common": common, "configurations": configurations}, indent=2)
)
groups = {}
rows = []
with (root / "active_learning.jsonl").open("w") as stream:
    for task, config in configurations:
        for budget in common["budgets"]:
            for delay in common["delays"]:
                for seed in common["seeds"]:
                    block = run_temporal_al_sweep(
                        task=task,
                        budgets=(budget,),
                        delays=(delay,),
                        seeds=(seed,),
                        q=common["q"],
                        **config,
                    )
                    assert {r["method"] for r in block} == set(config["methods"])
                    assert len(block) == len(config["methods"])
                    for row in block:
                        assert row["observations"] == budget == row["budget"]
                        assert row["seed"] == seed and row["delay"] == delay
                        assert all(row[m] is None or math.isfinite(row[m]) for m in METRICS[task])
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()
                        rows.append(row)
                        condition = tuple(
                            sorted(
                                (k, v)
                                for k, v in row.items()
                                if k not in (*METRICS[task], "seed", "method")
                            )
                        )
                        by_method = groups.setdefault(condition, {}).setdefault(row["method"], {})
                        assert seed not in by_method
                        by_method[seed] = row
assert len(rows) == sum(len(c["methods"]) for _, c in configurations) * 12
for task in METRICS:
    summary = summarize_temporal_al_sweep([r for r in rows if r["task"] == task])
    with (root / f"{task}_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
with (root / "active_learning_paired.jsonl").open("w") as stream:
    for condition, methods in groups.items():
        settings = dict(condition)
        baseline = methods["random"]
        for method, by_seed in methods.items():
            assert set(by_seed) == set(baseline) == set(common["seeds"])
            for metric in METRICS[settings["task"]]:
                diffs = [
                    r[metric] - baseline[s][metric]
                    for s, r in by_seed.items()
                    if r[metric] is not None and baseline[s][metric] is not None
                ]
                result = {
                    **settings,
                    "method": method,
                    "reference": "random",
                    "metric": metric,
                    "n_pairs": len(diffs),
                    "mean_difference": statistics.mean(diffs) if diffs else None,
                    "sd": statistics.stdev(diffs) if len(diffs) > 1 else None,
                }
                stream.write(json.dumps(result, allow_nan=False) + "\n")
print(f"Verified {len(rows)} temporal AL records")
