"""Evaluate discrete BO strategies using the existing deceptive binary fixture."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from threadpoolctl import threadpool_limits

DIMENSIONS, INITIAL, STEPS = (4, 6), 4, 6


def run(job):
    from combinatorial_bo_benchmark import binary_domain, oracle, propose

    scenario, method, seed = job
    dimension = int(scenario.removeprefix("binary"))
    row = {"scenario": scenario, "method": method, "seed": seed}
    torch.set_num_threads(1)
    with threadpool_limits(1):
        domain = binary_domain(dimension)
        rng = torch.Generator().manual_seed(seed)
        x = domain[torch.randperm(len(domain), generator=rng)[:INITIAL]]
        y = oracle(x)
        optimum = dimension + 2
        row.update(
            initial_sha256=hashlib.sha256(torch.cat((x, y), dim=-1).numpy().tobytes()).hexdigest(),
            initial_regret=optimum - y.max().item(),
            history=[],
        )
        for step in range(STEPS):
            torch.manual_seed(seed * 1009 + step)
            start = perf_counter()
            try:
                candidate = propose(method, x, y, domain, seed, step)
                seconds = perf_counter() - start
                if (
                    candidate.shape != (1, dimension)
                    or not ((candidate == 0) | (candidate == 1)).all()
                ):
                    raise ValueError("Proposed point is outside the binary domain.")
                if (candidate == x).all(dim=-1).any():
                    raise ValueError("Proposed point duplicates a previous evaluation.")
                observed = oracle(candidate)
            except (RuntimeError, ValueError, ArithmeticError) as error:
                return {**row, "status": "error", "error": str(error)}
            x, y = torch.cat((x, candidate)), torch.cat((y, observed))
            row["history"].append(
                {
                    "evaluations": len(x),
                    "candidate": candidate.flatten().tolist(),
                    "objective": observed.item(),
                    "regret": optimum - y.max().item(),
                    "fit_and_propose_seconds": seconds,
                }
            )
    return {**row, "status": "ok"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(100, 125)))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(set(args.seeds)) != len(args.seeds)
        or any(not 0 <= seed < 1_000_000 for seed in args.seeds)
    ):
        parser.error("Use unique seeds in [0, 1000000) and a positive worker count.")
    script = Path(__file__).resolve()
    root = script.parents[3]
    sys.path.insert(0, str(root / "examples"))
    from combinatorial_bo_benchmark import METHODS

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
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
        "cells": [(f"binary{d}", m) for d in DIMENSIONS for m in METHODS],
        "seeds": args.seeds,
        "initial": INITIAL,
        "steps": STEPS,
        "dimension": DIMENSIONS,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(s, m, seed) for seed in args.seeds for s, m in manifest["cells"]]
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.output / "results.jsonl").open("x", buffering=1) as out,
    ):
        for row in pool.imap(run, jobs, chunksize=1):
            out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
