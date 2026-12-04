"""Replay terminal multiclass fits and report one-vs-rest metrics by class."""

import argparse
import multiprocessing as mp
from collections import defaultdict
from itertools import chain
from math import isclose
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from ..advanced_bo.advanced_bo_comparison_report import distribution
from ..common.comparison_summary import write_csv
from .active_learning_comparison import classification_metrics, design, learner
from .active_learning_comparison_report import combine

METRICS = ("precision", "recall", "f1", "brier")


def replay(row):
    policy, q, seed = row["policy"], row["q"], row["seed"]
    x, y, pool, pool_y, test_x, test_y, _ = design("multiclass", seed)
    selected = list(chain.from_iterable(p["pool_indices"] for p in row["history"][:-1]))
    x = torch.cat((x, pool[selected]))
    y = torch.cat((y, pool_y[selected]))
    torch.set_num_threads(1)
    torch.manual_seed(seed * 101 + len(selected))
    with threadpool_limits(1):
        _, predict = learner("multiclass", policy, x, y, seed)
        with torch.no_grad():
            probabilities = predict(test_x)
        original = row["history"][-1]["metrics"]
        reproduced = classification_metrics("multiclass", test_y, probabilities)
        if original.keys() != reproduced.keys() or not all(
            isclose(value, original[name], abs_tol=1e-10) for name, value in reproduced.items()
        ):
            raise ValueError(
                f"Terminal scores differ from the original run for {(policy, q, seed)}."
            )

    observed = test_y.unsqueeze(1) == torch.arange(probabilities.shape[1])
    predicted = probabilities.argmax(dim=1, keepdim=True) == torch.arange(probabilities.shape[1])
    support = observed.sum(dim=0)
    positives = predicted.sum(dim=0)
    correct = (observed & predicted).sum(dim=0)
    brier = (probabilities - observed.to(probabilities.dtype)).square().mean(dim=0)
    return [
        {
            "policy": policy,
            "q": q,
            "seed": seed,
            "class": k,
            "test_support": int(n),
            "predicted_count": int(p),
            "correct_count": int(c),
            "precision": int(c) / int(p) if p > 0 else 0.0,
            "recall": int(c) / int(n) if n > 0 else 0.0,
            "f1": 2 * int(c) / int(n + p) if n + p > 0 else 0.0,
            "brier": score,
        }
        for k, (n, p, c, score) in enumerate(
            zip(support, positives, correct, brier.tolist(), strict=True)
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--specialist", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count.")
    torch.set_num_threads(1)
    _, records = combine(args.campaign, args.specialist)
    runs = [
        row
        for key, row in sorted(records.items())
        if key[0] == "multiclass" and row["status"] == "ok"
    ]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = list(chain.from_iterable(pool.imap(replay, runs, chunksize=1)))
    groups = defaultdict(list)
    for row in rows:
        groups[row["policy"], row["q"], row["class"]].append(row)

    summary = [
        {
            "policy": policy,
            "q": q,
            "class": label,
            "metric": metric,
            "seeds": len(group),
            **distribution([row[metric] for row in group]),
        }
        for (policy, q, label), group in groups.items()
        for metric in METRICS
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(
        args.output / "multiclass-per-class.csv",
        (
            "policy",
            "q",
            "seed",
            "class",
            "test_support",
            "predicted_count",
            "correct_count",
            *METRICS,
        ),
        rows,
    )
    write_csv(
        args.output / "multiclass-per-class-summary.csv",
        ("policy", "q", "class", "metric", "seeds", "mean", "sd", "p25", "median", "p75"),
        summary,
    )


if __name__ == "__main__":
    main()
