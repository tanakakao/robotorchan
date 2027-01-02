"""Paired small-scale Study control benchmark; output JSON Lines."""

import argparse
import json
from math import cos, pi
from time import perf_counter

import torch
from botorch.acquisition import qUpperConfidenceBound
from botorch.acquisition.logei import qLogExpectedImprovement

from robotorchan.study import (
    AcquisitionStage,
    AdaptiveAcquisitionRule,
    StagnationCondition,
    TargetStopping,
    create_study,
)


def objective(trial):
    x = trial.params["x"] - 0.37
    return -(x * x + 0.1 * (1 - cos(8 * pi * x)))


def run(seed, trials, method):
    torch.manual_seed(seed)
    options = {}
    stopping = []
    if method == "fixed":
        options["acquisition_schedule"] = [
            AcquisitionStage(0, qUpperConfidenceBound, {"beta": 2.0}),
            AcquisitionStage(6, qLogExpectedImprovement),
        ]
    elif method == "adaptive":
        options["adaptive_schedule"] = [
            AdaptiveAcquisitionRule(
                StagnationCondition(3, min_delta=0.001),
                acquisition=qUpperConfidenceBound,
                acquisition_kwargs={"beta": 4.0},
            )
        ]
    elif method == "refit":
        options["refit_interval"] = 3
    elif method == "early_stop":
        stopping = [TargetStopping(-0.001)]
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        seed=seed,
        n_initial_trials=3,
        acquisition=qLogExpectedImprovement,
        optimizer_kwargs={"num_restarts": 3, "raw_samples": 16},
        **options,
    )
    start = perf_counter()
    study.optimize(objective, max_evaluations=trials, stopping=stopping)
    elapsed = perf_counter() - start
    best = max(trial.value for trial in study.trials)
    return {
        "seed": seed,
        "method": method,
        "evaluations": len(study.trials),
        "best": best,
        "simple_regret": -best,
        "seconds": elapsed,
        "stop_reason": study.stop_reason,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--trials", type=int, default=12)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    for seed in args.seeds:
        for method in ("baseline", "fixed", "adaptive", "refit", "early_stop"):
            print(json.dumps(run(seed, args.trials, method)), flush=True)


if __name__ == "__main__":
    main()
