import csv
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from robotorchan.benchmarks import temporal_classification as classification
from robotorchan.benchmarks import temporal_online as online
from robotorchan.benchmarks.temporal_classification_adaptation import POLICIES

root = Path("temporal-output")
seeds = (10, 11, 12)
experiments = (
    (
        "online",
        ("scenario", "method"),
        list(itertools.product(online.SCENARIOS, online.METHODS)),
        (
            "rmse",
            "nlpd",
            "coverage_95",
            "prediction_seconds",
            "update_seconds",
            "max_retained_rows",
            "max_parameter_bytes",
            "refit_count",
        ),
    ),
    (
        "classification",
        ("scenario", "kind", "method"),
        list(
            itertools.product(
                classification.SCENARIOS, classification.KINDS, classification.METHODS
            )
        ),
        ("accuracy", "nll", "brier", "ece", "ordinal_mae", "ranked_probability_score"),
    ),
    (
        "adaptation",
        ("scenario", "kind", "experiment", "method"),
        [
            (s, k, e, m)
            for s in classification.SCENARIOS
            for k in classification.KINDS
            for e, methods in (
                ("refit", POLICIES),
                ("calibration", ("uncalibrated", "temperature")),
            )
            for m in methods
        ],
        ("accuracy", "nll", "brier", "ece", "ordinal_mae", "ranked_probability_score", "fit_count"),
    ),
)
for name, keys, cells, metrics in experiments:
    rows = [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]
    expected = {(seed, *cell) for seed in seeds for cell in cells}
    actual = {(r["seed"], *(r[k] for k in keys)) for r in rows}
    assert actual == expected and len(rows) == len(expected), name
    groups = defaultdict(list)
    for row in rows:
        for metric in metrics:
            value = row.get(metric)
            values = value if isinstance(value, list) else [value]
            for horizon, v in enumerate(values, start=1 if isinstance(value, list) else 0):
                key = (*(row[k] for k in keys), metric, horizon)
                groups[key].append(v)
    with (root / f"{name}_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*keys, "metric", "horizon", "n_total", "n_finite", "mean", "sd"])
        for key, values in sorted(groups.items()):
            finite = [v for v in values if v is not None and math.isfinite(v)]
            assert len(values) == len(seeds)
            writer.writerow(
                [
                    *key,
                    len(values),
                    len(finite),
                    statistics.mean(finite) if finite else "",
                    statistics.stdev(finite) if len(finite) > 1 else "",
                ]
            )
    print(f"{name}: verified {len(rows)} records")
