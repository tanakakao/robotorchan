"""Compare binary feasibility models on the measured concrete slump catalog."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.exceptions.errors import ModelFittingError

from threadpoolctl import threadpool_limits

from robotorchan.models import SingleTaskGP
from robotorchan.models.classification.binary import RandomForestBinaryClassifier
from robotorchan.semantics.probability import ClassificationProbabilityOfFeasibility

from ..optimization.run import git_commit
from ..surrogates import fit_classification_gp
from .real_data_comparison import MAXITER, SOURCES, botorch_scores, load_pool

METHODS = ("random", "binary_gp", "random_forest", "continuous_gp")
INITIAL = 4
BUDGET = 12
EPOCHS = 35
TREES = 64


def binary_scores(method, train_x, strength, labels, candidates, seed):
    """Score q=1 candidates using only strength and the observed pass/fail labels."""
    if labels.unique().numel() == 1:
        # Beta(1, 1) prior for the constant pass probability until both classes are observed.
        probability = ((labels.sum() + 1) / (len(labels) + 2)).expand(len(candidates))
    else:
        if method == "binary_gp":
            model = fit_classification_gp("binary", train_x, labels.to(train_x.dtype), EPOCHS)
        elif method == "random_forest":
            model = RandomForestBinaryClassifier(
                train_x, labels, n_estimators=TREES, n_jobs=1, random_state=seed
            )
            model.fit()
        else:
            raise ValueError(f"Unknown classifier {method}.")
        with torch.no_grad():
            probability = ClassificationProbabilityOfFeasibility(model.eval())(candidates)

    if probability.shape != (len(candidates),) or not torch.isfinite(probability).all():
        raise FloatingPointError("Invalid feasibility probability.")
    if not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError("Feasibility probabilities must be in [0, 1].")

    best = strength[labels]
    if not len(best):
        return probability.numpy(), "feasibility"
    if not probability.any():
        return probability.numpy(), "zero_probability_fallback"

    objective = SingleTaskGP(train_x, strength.unsqueeze(-1))
    objective.fit(optimizer_kwargs={"options": {"maxiter": MAXITER}})
    with torch.no_grad():
        log_ei = LogExpectedImprovement(objective.eval(), best_f=best.max())
        return (log_ei(candidates.unsqueeze(-2)) + probability.log()).numpy(), "improvement"


def initial_ids(size, seed):
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed))[:INITIAL].tolist()


def trial(job):
    method, seed, data_dir = job
    torch.set_num_threads(1)
    pool = load_pool("slump", data_dir)
    ids = initial_ids(len(pool.x), seed)
    rng = np.random.default_rng(seed + 10_000_000)
    history = []
    row = dict(method=method, seed=seed, status="ok", history=history)
    seen = torch.zeros(len(pool.x), dtype=torch.bool)

    def reveal(index, policy):
        seen[index] = True
        observation = pool.y[index]
        history.append(
            dict(
                id=index,
                objective=observation[0].item(),
                passed=bool(pool.feasible(observation)),
                policy=policy,
            )
        )

    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            for index in ids:
                reveal(index, "initial")
            for step in range(INITIAL, BUDGET):
                torch.manual_seed(seed * 101 + step)
                remaining = (~seen).nonzero(as_tuple=True)[0]
                if method == "random":
                    chosen, policy = int(rng.integers(len(remaining))), "random"
                else:
                    sampled = [point["id"] for point in history]
                    train_x = pool.x[sampled]
                    candidates = pool.x[remaining]
                    strength = torch.tensor(
                        [point["objective"] for point in history], dtype=train_x.dtype
                    )
                    labels = torch.tensor([point["passed"] for point in history])
                    if method == "continuous_gp":
                        best = strength[labels].max().item() if labels.any() else None
                        score = botorch_scores(
                            "robotorchan",
                            train_x,
                            pool.y[sampled],
                            candidates,
                            pool.constraint,
                            best,
                        )
                        policy = "feasibility" if best is None else "improvement"
                    else:
                        score, policy = binary_scores(
                            method, train_x, strength, labels, candidates, seed + step
                        )
                    if (
                        score.shape != (len(remaining),)
                        or np.isnan(score).any()
                        or np.isposinf(score).any()
                        or not np.isfinite(score).any()
                    ):
                        raise FloatingPointError("Invalid candidate scores.")
                    # Includes the single-class constant-PoF and all-zero RF cases.
                    chosen = int(rng.choice(np.flatnonzero(score == score.max())))
                reveal(int(remaining[chosen]), policy)
        except (ModelFittingError, ValueError, RuntimeError, ArithmeticError) as error:
            row.update(status="error", error_type=type(error).__name__, error=str(error))
    row["warning_types"] = sorted({w.category.__name__ for w in caught})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 125)))
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(set(args.seeds)) != len(args.seeds)
        or not all(0 <= seed < 1_000_000 for seed in args.seeds)
    ):
        parser.error("Use unique seeds in [0, 1000000) and a positive worker count.")
    pool = load_pool("slump", args.data_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        base_commit=git_commit(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_url=SOURCES["slump"][0],
        source_sha256=SOURCES["slump"][1],
        pass_bounds_cm=pool.constraint.bounds,
        candidate_count=len(pool.x),
        passing_candidates=int(pool.feasible(pool.y).sum()),
        initial=INITIAL,
        budget=BUDGET,
        methods=METHODS,
        seeds=args.seeds,
        gp_fit_maxiter=MAXITER,
        classifier_epochs=EPOCHS,
        forest_trees=TREES,
        device="cpu",
        dtype="float64",
        numeric_threads=1,
        workers=args.workers,
        platform=platform.platform(),
        python=platform.python_version(),
        packages={
            name: version(name)
            for name in ("numpy", "pandas", "torch", "botorch", "gpytorch", "scikit-learn", "scipy")
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(method, seed, args.data_dir) for method in METHODS for seed in args.seeds]
    with (
        mp.get_context("spawn").Pool(args.workers) as workers,
        (args.output / "trials.jsonl").open("w") as stream,
    ):
        for row in workers.imap(trial, jobs):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
