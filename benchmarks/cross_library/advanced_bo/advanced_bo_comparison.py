"""Run the causal, decoupled, robust, and lookahead Phase 6 campaigns."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
import warnings
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.knowledge_gradient import qKnowledgeGradient
from botorch.acquisition.monte_carlo import qSimpleRegret
from botorch.acquisition.multi_step_lookahead import qMultiStepLookahead
from botorch.acquisition.risk_measures import Expectation
from botorch.exceptions.errors import ModelFittingError
from botorch.exceptions.warnings import OptimizationWarning
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import InputPerturbation
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood
from threadpoolctl import threadpool_limits

from robotorchan.benchmarks.causal import run_causal_benchmark
from robotorchan.benchmarks.decoupled.core import run_decoupled_benchmark
from robotorchan.benchmarks.multiobjective_problems import branin_currin
from robotorchan.benchmarks.standard_problems import branin
from robotorchan.optim.one_shot.initialization import gen_augmented_one_shot_initial_conditions

from .turbo_comparison import fit, sobol

CELLS = {
    "causal": ("gp_bo", "random", "cbo", "gp_scm"),
    "decoupled": ("coupled_sobol", "decoupled_sobol", "coupled_epig", "decoupled_epig"),
    "robust": ("nominal_qsr", "expected_qsr"),
    "lookahead": ("logei", "kg", "two_step"),
}
INITIAL, ROBUST_STEPS, LOOKAHEAD_STEPS = 6, 5, 4
BUDGET, OUTPUT_COSTS = 24, (1, 3)
SEARCH = {"num_restarts": 3, "raw_samples": 32, "options": {"maxiter": 25}}


def fingerprint(x, y):
    return hashlib.sha256(torch.cat((x, y), dim=-1).numpy().tobytes()).hexdigest()


def causal(method, seed, history):
    (trajectory,) = run_causal_benchmark(
        seeds=(seed,),
        methods=(method,),
        n_iterations=4,
        n_initial_per_set=2,
        num_restarts=2,
        raw_samples=24,
        mc_samples=32,
    )
    history.extend(asdict(point) for point in trajectory.steps)
    return {}


def decoupled(method, seed, history):
    mode, policy = method.split("_")
    history.extend(
        run_decoupled_benchmark(
            branin_currin(),
            seed=seed,
            budget=BUDGET,
            output_costs=OUTPUT_COSTS,
            decoupled=mode == "decoupled",
            policy=policy,
        )
    )
    return {}


def robust_reward(x):
    """Asymmetric deployment trade-off between a narrow and broad peak."""
    return torch.exp(-((x - 0.25) / 0.040).square()) + 0.78 * torch.exp(
        -((x - 0.74) / 0.17).square()
    )


def robust(method, seed, history):
    x = sobol(INITIAL, 1, seed)
    y = robust_reward(x)
    signature = fingerprint(x, y)
    bounds = x.new_tensor([[0.0], [1.0]])
    offsets = torch.linspace(-0.12, 0.12, 7, dtype=x.dtype).unsqueeze(-1)
    grid = torch.linspace(0.0, 1.0, 257, dtype=x.dtype).unsqueeze(-1)
    expected_on_grid = robust_reward((grid.unsqueeze(1) + offsets).clamp(0, 1)).mean(dim=1)
    grid_optimum = expected_on_grid.max().item()
    expected = method == "expected_qsr"
    for step in range(ROBUST_STEPS + 1):
        started = perf_counter()
        torch.manual_seed(seed * 1009 + step)
        transform = InputPerturbation(offsets, bounds=bounds) if expected else None
        model = SingleTaskGP(x, y, input_transform=transform)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        model.eval()
        with torch.no_grad():
            mean = model.posterior(grid).mean.reshape(len(grid), -1).mean(dim=-1)
        index = int(mean.argmax())
        point = {
            "evaluations": len(x),
            "recommendation": grid[index].item(),
            "deployment_score": expected_on_grid[index].item(),
            "deployment_regret": grid_optimum - expected_on_grid[index].item(),
            "nominal_score": robust_reward(grid[index]).item(),
            "fit_and_recommend_seconds": perf_counter() - started,
        }
        if step < ROBUST_STEPS:
            start = perf_counter()
            acquisition = qSimpleRegret(
                model,
                sampler=SobolQMCNormalSampler(torch.Size([16]), seed=seed * 1009 + step),
                objective=Expectation(n_w=len(offsets)) if expected else None,
            )
            candidate, _ = optimize_acqf(acquisition, bounds, q=1, **SEARCH)
            point["propose_seconds"] = perf_counter() - start
            validate_candidate(candidate, 1)
            point["candidate"] = candidate.item()
            value = robust_reward(candidate)
            point["observation"] = value.item()
            x, y = torch.cat((x, candidate.detach())), torch.cat((y, value.detach()))
        history.append(point)
    return {"initial_sha256": signature, "grid_optimum": grid_optimum}


def validate_candidate(candidate, d):
    if candidate.shape != (1, d) or not ((candidate >= 0) & (candidate <= 1)).all():
        raise ValueError("Invalid proposed candidate.")


def lookahead(method, seed, history):
    problem = branin()

    def objective(x):
        return problem.objective(problem.bounds[0] + x * (problem.bounds[1] - problem.bounds[0]))

    x = sobol(INITIAL, 2, seed)
    y = objective(x)
    signature = fingerprint(x, y)
    bounds = x.new_tensor([[0, 0], [1, 1]])
    optimum = problem.optimal_value.item()
    best = y.min().item()
    history.append({"evaluations": len(x), "regret": best - optimum})
    for step in range(LOOKAHEAD_STEPS):
        started = perf_counter()
        step_seed = seed * 1009 + step
        torch.manual_seed(step_seed)
        model = fit(x, -y)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        kwargs = {}
        if method == "kg" or (method == "two_step" and step == LOOKAHEAD_STEPS - 1):
            sampler = SobolQMCNormalSampler(torch.Size([4]), seed=step_seed)
            acq = qKnowledgeGradient(model, num_fantasies=4, sampler=sampler)
        elif method == "two_step":
            acq = qMultiStepLookahead(
                model,
                batch_sizes=[1, 1],
                samplers=[
                    SobolQMCNormalSampler(torch.Size([2]), seed=step_seed + i) for i in range(2)
                ],
            )
            kwargs["ic_generator"] = gen_augmented_one_shot_initial_conditions
        else:
            acq = LogExpectedImprovement(model, best_f=-best)
        candidate, _ = optimize_acqf(acq, bounds, q=1, **SEARCH, **kwargs)
        propose_seconds = perf_counter() - started
        validate_candidate(candidate, 2)
        value = objective(candidate)
        x, y = torch.cat((x, candidate.detach())), torch.cat((y, value.detach()))
        best = min(best, value.item())
        history.append(
            {
                "evaluations": len(x),
                "candidate_unit": candidate[0].tolist(),
                "objective": value.item(),
                "regret": best - optimum,
                "fit_seconds": fit_seconds,
                "propose_seconds": propose_seconds,
            }
        )
    return {"initial_sha256": signature, "optimum": optimum}


CAMPAIGNS = {"causal": causal, "decoupled": decoupled, "robust": robust, "lookahead": lookahead}


def run(job):
    scenario, method, seed = job
    row = {"scenario": scenario, "method": method, "seed": seed, "history": []}
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", OptimizationWarning)
        warnings.simplefilter("always", RuntimeWarning)
        started = perf_counter()
        try:
            row.update(CAMPAIGNS[scenario](method, seed, row["history"]))
            row["status"] = "ok"
        except (ModelFittingError, ArithmeticError, RuntimeError, ValueError) as error:
            row.update(status="error", error_type=type(error).__name__, error=str(error))
        row["runtime_seconds"] = perf_counter() - started
    row["warning_counts"] = dict(
        Counter(
            warning.category.__name__
            for warning in caught
            if issubclass(warning.category, (OptimizationWarning, RuntimeWarning))
        )
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(100, 125)))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(set(args.seeds)) != len(args.seeds)
        or not all(0 <= seed < 1_000_000 for seed in args.seeds)
    ):
        parser.error("Use unique seeds in [0, 1000000) and a positive worker count.")
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve()
    lock = source.parents[1] / "requirements" / "requirements-linux-x86_64-py312.lock"
    manifest = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source.parents[3], text=True
        ).strip(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "botorch", "gpytorch", "numpy", "scipy")},
        "dtype": "float64",
        "device": "cpu",
        "workers": args.workers,
        "numeric_threads": 1,
        "logical_cpus": mp.cpu_count(),
        "cells": CELLS,
        "seeds": args.seeds,
        "causal": {
            "initial_per_set": 2,
            "steps": 4,
            "near_optimal_threshold": 0.01,
            "mc_samples": 32,
            "num_restarts": 2,
            "raw_samples": 24,
        },
        "decoupled": {"budget": BUDGET, "initial_cost": 16, "output_costs": OUTPUT_COSTS},
        "robust": {
            "initial": INITIAL,
            "steps": ROBUST_STEPS,
            "grid_points": 257,
            "offset_range": [-0.12, 0.12],
            "offset_count": 7,
            "mc_samples": 16,
        },
        "lookahead": {
            "initial": INITIAL,
            "steps": LOOKAHEAD_STEPS,
            "kg_fantasies": 4,
            "tree_fantasies": [2, 2],
        },
        "search": SEARCH,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(s, m, seed) for seed in args.seeds for s, methods in CELLS.items() for m in methods]
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.output / "results.jsonl").open("x", buffering=1) as stream,
    ):
        for row in pool.imap_unordered(run, jobs, chunksize=1):
            stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
