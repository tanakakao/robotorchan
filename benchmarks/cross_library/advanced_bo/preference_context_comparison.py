"""Run matched preference and contextual BO campaigns with held-out evaluation."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
import sys
from importlib.metadata import version
from math import acos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.preference import AnalyticExpectedUtilityOfBestOption
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models import PairwiseGP as BoTorchPairwiseGP
from botorch.models.pairwise_gp import PairwiseLaplaceMarginalLogLikelihood
from botorch.optim import optimize_acqf
from threadpoolctl import threadpool_limits

from robotorchan.models import PairwiseGP
from robotorchan.optim.contextual import ContextualOptimizer

from .turbo_comparison import fit, sobol

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from benchmarks.advanced_bo.contextual.contextual_study import objective as contextual_reward  # noqa: E402
from examples.preference_eubo_benchmark import compare_pair, utility  # noqa: E402

METHODS = {
    "preference": ("random_pair", "robotorchan_eubo", "botorch_eubo"),
    "contextual": ("blind_logei", "robotorchan_context_logei", "botorch_context_logei"),
}
INITIAL, STEPS, GRID_POINTS = 4, 6, 257
SEARCH = {"num_restarts": 3, "raw_samples": 32, "options": {"maxiter": 40}}
PREF_FIT = {"options": {"maxiter": 20, "maxls": 100}}


def signature(*tensors):
    return hashlib.sha256(b"".join(t.numpy().tobytes() for t in tensors)).hexdigest()


def preference_model(x, labels, method):
    if method == "botorch_eubo":
        model = BoTorchPairwiseGP(x, labels)
        mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll, optimizer_kwargs=PREF_FIT)
    else:
        model = PairwiseGP(x, labels)
        model.fit(optimizer_kwargs=PREF_FIT)
    return model.eval()


def preference(method, seed, history):
    initial_pairs = sobol(2, 2, seed)
    x = initial_pairs.reshape(-1, 1)
    labels = torch.cat([compare_pair(pair[:, None], 2 * i) for i, pair in enumerate(initial_pairs)])
    design = signature(x, labels)
    holdout = sobol(64, 2, seed + 10_000)
    truth = utility(holdout.reshape(-1, 1)).reshape(-1, 2).diff().squeeze(-1) > 0
    grid = torch.linspace(0, 1, GRID_POINTS, dtype=torch.double).unsqueeze(-1)
    optimum_x = acos(-0.35 / (2 * pi)) / (2 * pi)
    optimum = utility(x.new_tensor([[optimum_x]])).item()
    random_pairs = torch.rand(4, 2, generator=torch.Generator().manual_seed(seed), dtype=x.dtype)
    for step in range(5):
        step_seed = (seed * 1009 + step) % (2**32)
        torch.manual_seed(step_seed)
        # BoTorch's Laplace solver also initializes from NumPy's RNG.
        np.random.seed(step_seed)
        start = perf_counter()
        model = preference_model(x, labels, method)
        fit_seconds = perf_counter() - start
        with torch.no_grad():
            means = model.posterior(torch.cat((grid, holdout.reshape(-1, 1)))).mean.squeeze(-1)
        recommendation = grid[means[:GRID_POINTS].argmax()].item()
        predicted = means[GRID_POINTS:].reshape(-1, 2).diff().squeeze(-1) > 0
        record = {
            "evaluations": len(labels),
            "recommendation": recommendation,
            "regret": optimum - utility(x.new_tensor([[recommendation]])).item(),
            "heldout_accuracy": (predicted == truth).double().mean().item(),
            "fit_seconds": fit_seconds,
        }
        if step < 4:
            start = perf_counter()
            if method == "random_pair":
                pair = random_pairs[step].unsqueeze(-1)
            else:
                acquisition = AnalyticExpectedUtilityOfBestOption(pref_model=model)
                pair, _ = optimize_acqf(
                    acq_function=acquisition, bounds=x.new_tensor([[0], [1]]), q=2, **SEARCH
                )
            record["propose_seconds"] = perf_counter() - start
            if pair.shape != (2, 1) or not ((pair >= 0) & (pair <= 1)).all():
                raise ValueError("Invalid preference query.")
            if (pair[0] - pair[1]).abs().item() <= 1e-4:
                raise ValueError("Pair does not distinguish two alternatives.")
            comparison = compare_pair(pair, len(x))
            record["query"] = pair.squeeze(-1).tolist()
            record["preferred_index"] = int(comparison[0, 0]) - len(x)
            labels = torch.cat((labels, comparison))
            x = torch.cat((x, pair.detach()))
        history.append(record)
    return {
        "initial_sha256": design,
        "heldout_sha256": signature(holdout, truth),
        "initial_pairs": initial_pairs.tolist(),
        "initial_preferences": labels[:2].tolist(),
    }


def fit_context_model(x, y, blind):
    return fit(x[:, :1] if blind else x, y)


def contextual(method, seed, history):
    design = sobol(INITIAL + STEPS, 2, seed)
    x = design[:INITIAL]
    y = contextual_reward(x[:, :1], x[:, 1:])
    initial_hash = signature(x, y)
    contexts = design[INITIAL:, 1:]
    heldout_contexts = torch.linspace(0.05, 0.95, 19, dtype=x.dtype)
    grid = torch.linspace(0, 1, GRID_POINTS, dtype=x.dtype)
    grid_pairs = torch.cartesian_prod(heldout_contexts, grid)[:, [1, 0]]
    blind = method == "blind_logei"
    bounds = x.new_tensor([[0, 0], [1, 1]])
    optimizer = ContextualOptimizer(decision_indices=(0,), context_indices=(1,), bounds=bounds)
    for step, context in enumerate(contexts):
        torch.manual_seed(seed * 1009 + step)
        start = perf_counter()
        model = fit_context_model(x, y, blind)
        fit_seconds = perf_counter() - start
        acquisition = LogExpectedImprovement(model, best_f=y.max())
        start = perf_counter()
        if method == "robotorchan_context_logei":
            candidate, _ = optimizer.optimize(acq_function=acquisition, context=context, **SEARCH)
        elif blind:
            decision, _ = optimize_acqf(acquisition, bounds=bounds[:, :1], q=1, **SEARCH)
            candidate = torch.cat((decision, context.reshape(1, 1)), dim=1)
        else:
            candidate, _ = optimize_acqf(
                acquisition, bounds=bounds, q=1, fixed_features={1: context.item()}, **SEARCH
            )
        propose_seconds = perf_counter() - start
        if (
            candidate.shape != (1, 2)
            or candidate[0, 1].item() != context.item()
            or not ((candidate >= 0) & (candidate <= 1)).all()
        ):
            raise ValueError("Candidate violates bounds or changes context.")
        decision = candidate[0, 0].item()
        regret = (decision - context.item()) ** 2
        value = contextual_reward(candidate[:, :1], context)
        x, y = torch.cat((x, candidate.detach())), torch.cat((y, value.detach()))
        history.append(
            {
                "evaluations": len(x),
                "context": context.item(),
                "decision": decision,
                "objective": value.item(),
                "regret": regret,
                "fit_seconds": fit_seconds,
                "propose_seconds": propose_seconds,
            }
        )
    torch.manual_seed(seed * 1009 + STEPS)
    start = perf_counter()
    model = fit_context_model(x, y, blind)
    final_fit_seconds = perf_counter() - start
    with torch.no_grad():
        inputs = grid.unsqueeze(-1) if blind else grid_pairs
        mean = model.posterior(inputs).mean.reshape(-1, GRID_POINTS)
    recommendations = grid[mean.argmax(dim=-1)].expand_as(heldout_contexts)
    return {
        "initial_sha256": initial_hash,
        "initial_observations": torch.cat((design[:INITIAL], y[:INITIAL]), dim=-1).tolist(),
        "heldout_sha256": signature(heldout_contexts),
        "heldout_contexts": heldout_contexts.tolist(),
        "heldout_recommendations": recommendations.tolist(),
        "heldout_policy_regret": (recommendations - heldout_contexts).square().mean().item(),
        "final_fit_seconds": final_fit_seconds,
    }


def run(job):
    scenario, method, seed = job
    row = {"scenario": scenario, "method": method, "seed": seed, "history": []}
    torch.set_num_threads(1)
    with threadpool_limits(1):
        try:
            evaluate = preference if scenario == "preference" else contextual
            return {**row, **evaluate(method, seed, row["history"]), "status": "ok"}
        except (ModelFittingError, RuntimeError, ValueError, ArithmeticError) as error:
            return {
                **row,
                "status": "error",
                "error_type": type(error).__name__,
                "error": str(error),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 125)))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use unique nonnegative seeds and a positive worker count.")
    args.output.mkdir(parents=True, exist_ok=False)
    requirements = Path(__file__).resolve().parents[1] / "requirements"
    lock = requirements / "requirements-linux-x86_64-py312.lock"
    manifest = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "botorch", "gpytorch", "numpy", "scipy")},
        "device": "cpu",
        "dtype": "float64",
        "workers": args.workers,
        "numeric_threads": 1,
        "methods": METHODS,
        "seeds": args.seeds,
        "preference_initial_queries": 2,
        "preference_total_queries": 6,
        "heldout_pairs": 64,
        "contextual_initial_evaluations": INITIAL,
        "contextual_new_evaluations": STEPS,
        "heldout_contexts": 19,
        "recommendation_grid_points": GRID_POINTS,
        "optimizer": SEARCH,
        "preference_fit": PREF_FIT,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(s, m, seed) for seed in args.seeds for s, methods in METHODS.items() for m in methods]
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.output / "results.jsonl").open("x", buffering=1) as stream,
    ):
        for row in pool.imap(run, jobs, chunksize=1):
            stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
