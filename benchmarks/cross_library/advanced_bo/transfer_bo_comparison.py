"""Measure transfer gains and losses on the existing quadratic transfer fixture."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from threadpoolctl import threadpool_limits

from robotorchan.optim.transfer.rgpe_sequential import propose_rgpe_candidate
from robotorchan.optim.transfer.taf_sequential import propose_taf_candidate

from .turbo_comparison import fit, sobol

TARGET = 0.75
SOURCE_OPTIMA = {"aligned": 0.70, "misaligned": 0.05}
CELLS = (("shared", "target_ei"), *((s, m) for s in SOURCE_OPTIMA for m in ("taf", "rgpe")))
INITIAL, STEPS, SOURCE_POINTS, BOOTSTRAPS = 4, 4, 8, 64
SEARCH = {"raw_samples": 32, "num_restarts": 2}


def objective(x, optimum):
    return -(x - optimum).square()


def trajectory(scenario, method, seed):
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    x = sobol(INITIAL, 1, seed)
    y = objective(x, TARGET)
    signature = hashlib.sha256(torch.cat((x, y), dim=-1).numpy().tobytes()).hexdigest()
    initial_best = y.max().item()
    torch.manual_seed(seed)
    start = perf_counter()
    models = []
    if scenario != "shared":
        source_x = torch.linspace(0, 1, SOURCE_POINTS, dtype=torch.double).unsqueeze(-1)
        models = [fit(source_x, objective(source_x, SOURCE_OPTIMA[scenario]))]
    source_seconds = perf_counter() - start
    trace = []
    for step in range(STEPS):
        step_seed = seed * 1009 + step
        torch.manual_seed(step_seed)
        start = perf_counter()
        if method == "rgpe":
            candidate, weights = propose_rgpe_candidate(
                models, x, y, bounds, n_bootstrap=BOOTSTRAPS, seed=step_seed, **SEARCH
            )
        else:
            weights = x.new_tensor([1.0] if not models else [0.5, 0.5])
            candidate = propose_taf_candidate(
                models, x, y, bounds, weights, seed=step_seed, **SEARCH
            )
        seconds = perf_counter() - start
        if (
            candidate.shape != (1, 1)
            or not (torch.isfinite(candidate) & (candidate >= 0) & (candidate <= 1)).all()
        ):
            raise ValueError("Candidate violates shape or bounds.")
        observed = objective(candidate, TARGET)
        x, y = torch.cat((x, candidate)), torch.cat((y, observed))
        trace.append(
            {
                "evaluations": len(x),
                "candidate": candidate.item(),
                "objective": observed.item(),
                "regret": -y.max().item(),
                "model_weights": weights.tolist(),
                "fit_and_propose_seconds": seconds,
            }
        )
    return {
        "initial_sha256": signature,
        "initial_regret": -initial_best,
        "historical_source_evaluations": SOURCE_POINTS if models else 0,
        "source_fit_seconds": source_seconds,
        "history": trace,
    }


def run(job):
    scenario, method, seed = job
    row = {"scenario": scenario, "method": method, "seed": seed}
    torch.set_num_threads(1)
    with threadpool_limits(1):
        try:
            return {**row, "status": "ok", **trajectory(scenario, method, seed)}
        except (RuntimeError, ValueError, ArithmeticError) as error:
            return {**row, "status": "error", "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(100, 125)))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(set(args.seeds)) != len(args.seeds)
        or any(not 0 <= seed < 1_000_000 for seed in args.seeds)
    ):
        parser.error("Use unique seeds in [0, 1000000) and a positive worker count.")
    args.output.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).resolve()
    manifest = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=script.parents[3], text=True
        ).strip(),
        "lock_sha256": hashlib.sha256(
            (
                script.parents[1] / "requirements" / "requirements-linux-x86_64-py312.lock"
            ).read_bytes()
        ).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "botorch", "gpytorch")},
        "device": "cpu",
        "dtype": "float64",
        "workers": args.workers,
        "numeric_threads": 1,
        "cells": CELLS,
        "seeds": args.seeds,
        "initial": INITIAL,
        "steps": STEPS,
        "target_optimum": TARGET,
        "source_optima": SOURCE_OPTIMA,
        "source_points": SOURCE_POINTS,
        "rgpe_bootstraps": BOOTSTRAPS,
        "optimizer": SEARCH,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(s, m, seed) for seed in args.seeds for s, m in CELLS]
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.output / "results.jsonl").open("x", buffering=1) as out,
    ):
        for row in pool.imap(run, jobs, chunksize=1):
            out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
