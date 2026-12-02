"""Budget and delay sensitivity experiments across temporal AL benchmarks."""

import math
from itertools import product
from statistics import mean, stdev

from robotorchan.benchmarks.temporal_al import run_temporal_al_benchmark
from robotorchan.benchmarks.temporal_classification_al import (
    run_temporal_classification_al_benchmark,
)
from robotorchan.benchmarks.temporal_level_set import run_temporal_level_set_benchmark

RUNNERS = {
    "regression": run_temporal_al_benchmark,
    "classification": run_temporal_classification_al_benchmark,
    "level_set": run_temporal_level_set_benchmark,
}
METRICS = {
    "regression": ("rmse", "latent_nlpd", "latent_coverage", "mean_variance"),
    "classification": ("accuracy", "nll", "brier", "ordinal_mae", "ranked_probability_score"),
    "level_set": ("iou", "false_safe_rate", "false_reject_rate", "brier"),
}


def run_temporal_al_sweep(
    *,
    task="regression",
    budgets=(2, 4, 8),
    delays=(0.0, 0.1, 0.3),
    seeds=(0, 1, 2),
    q=1,
    cost_per_observation=1.0,
    **benchmark_kwargs,
):
    """Run independent fixed-horizon experiments at each observation budget.

    Budgets count newly acquired observations, excluding initial training data.
    Each budget must be divisible by q and contain at least two decision rounds.
    Costs are accounting units, not a cost-aware candidate selection policy.
    """
    if (
        task not in RUNNERS
        or type(q) is not int
        or q < 1
        or not budgets
        or not delays
        or not seeds
        or len(set(budgets)) != len(budgets)
        or len(set(delays)) != len(delays)
        or len(set(seeds)) != len(seeds)
        or any(type(b) is not int or b < 2 * q or b % q for b in budgets)
        or any(not math.isfinite(d) or not 0 <= d <= 0.5 for d in delays)
        or any(type(s) is not int or s < 0 for s in seeds)
        or not math.isfinite(cost_per_observation)
        or cost_per_observation <= 0
        or {"rounds", "seed", "delay"} & benchmark_kwargs.keys()
    ):
        raise ValueError("Invalid temporal AL sweep settings")
    rows = []
    for budget, delay, seed in product(budgets, delays, seeds):
        results = RUNNERS[task](
            rounds=budget // q, q=q, delay=delay, seed=seed, **benchmark_kwargs
        )
        for row in results:
            rows.append(
                {
                    **row,
                    "task": task,
                    "budget": budget,
                    "cost_per_observation": cost_per_observation,
                    "total_cost": budget * cost_per_observation,
                }
            )
    return rows


def summarize_temporal_al_sweep(rows):
    """Group by every recorded experimental condition except seed and metrics."""
    groups = {}
    for row in rows:
        metrics = METRICS[row["task"]]
        key = tuple(sorted((k, v) for k, v in row.items() if k not in (*metrics, "seed")))
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, group in groups.items():
        if len({row["seed"] for row in group}) != len(group):
            raise ValueError("Duplicate seed within sweep condition")
        summary = dict(key)
        summary["n"] = len(group)
        for metric in METRICS[summary["task"]]:
            values = [row[metric] for row in group if row[metric] is not None]
            summary[metric + "_mean"] = mean(values) if values else None
            summary[metric + "_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(summary)
    return summaries
