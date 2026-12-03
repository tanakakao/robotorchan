"""Compare global and trust-region Thompson sampling on two high-dimensional problems."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.generation import MaxPosteriorSampling
from botorch.models import SingleTaskGP
from botorch.test_functions.synthetic import Ackley
from gpytorch.mlls import ExactMarginalLogLikelihood
from threadpoolctl import threadpool_limits

from robotorchan.benchmarks.high_dimensional_problems import sparse_sphere_50
from robotorchan.optim.trust_region import TuRBOMultiRegionState, TuRBOState, TuRBOStrategy

PROBLEMS = ("ackley20", "sparse_sphere_50")
METHODS = ("sobol", "global_ts", "turbo_1", "turbo_3")
INITIAL, Q, REGIONS, POOL = 12, 4, 3, 96


def sobol(n, d, seed):
    return torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(n, dtype=torch.double)


def problem_for(name):
    if name == "ackley20":
        ackley = Ackley(dim=20).double()
        return 20, lambda x: -ackley(15 * x - 5).unsqueeze(-1)
    problem = sparse_sphere_50()
    return 50, lambda x: -problem.evaluate_truth(x)


def fit(x, y):
    model = SingleTaskGP(x, y)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model.eval()


def seeded_state(d, best):
    return TuRBOState(dim=d, batch_size=Q, best_value=best, observed_best_value=best)


def trajectory(name, method, seed, steps):
    d, objective = problem_for(name)
    design = sobol(INITIAL + steps * Q if method == "sobol" else INITIAL, d, seed)
    x = design[:INITIAL]
    y = objective(x)
    initial_x, initial_y = x, y
    bounds = x.new_tensor([[0] * d, [1] * d])
    initial_hash = hashlib.sha256(x.numpy().tobytes()).hexdigest()
    initial_best = y.max().item()
    history = []
    single = multi = None
    if method == "turbo_1":
        single = TuRBOStrategy(bounds, center=x[y.argmax()], state=seeded_state(d, initial_best))
    if method == "turbo_3":
        indices = [torch.arange(i, INITIAL, REGIONS) for i in range(REGIONS)]
        centers = torch.stack([x[ids[y[ids].argmax()]] for ids in indices])
        multi = TuRBOMultiRegionState(
            bounds,
            centers,
            batch_size=Q,
            states=[seeded_state(d, y[i].max().item()) for i in indices],
        )
        for i, ids in enumerate(indices):
            multi.append_observations(i, x[ids], y[ids])

    for step in range(steps):
        step_seed = seed * 1009 + step * 11
        torch.manual_seed(step_seed)
        start = perf_counter()
        counts = lengths = restarts = None
        if single is not None:
            if single.state.restart_triggered:
                single.restart(seed=step_seed)
            single.seed = step_seed
            candidate = single.thompson_sample(fit(x, y), q=Q, n_candidates=POOL).candidates
        elif multi is not None:
            for index, region in enumerate(multi.regions):
                if region.state.restart_triggered:
                    ids = indices[index]
                    center = initial_x[ids[initial_y[ids].argmax()]]
                    multi.restart_region(index, center=center)
                    multi.set_region_data(index, initial_x[ids], initial_y[ids])
                    best = initial_y[ids].max().item()
                    region.state = replace(region.state, best_value=best, observed_best_value=best)
                multi.set_model(index, fit(region.train_X, region.train_Y))
            candidate, region_ids, assigned = multi.propose_batch(
                q=Q, n_candidates=POOL // REGIONS, seed=step_seed
            )
            counts = assigned.tolist()
        elif method == "global_ts":
            chooser = MaxPosteriorSampling(fit(x, y), replacement=False)
            with torch.no_grad():
                candidate = chooser(sobol(POOL, d, step_seed), num_samples=Q)
        else:
            candidate = design[INITIAL + step * Q : INITIAL + (step + 1) * Q]
        seconds = perf_counter() - start
        if (
            candidate.shape != (Q, d)
            or not (torch.isfinite(candidate) & (candidate >= 0) & (candidate <= 1)).all()
        ):
            raise ValueError("Candidate batch violates bounds or shape.")
        observed = objective(candidate)
        if single is not None:
            single.update_state(observed, candidates=candidate)
            lengths, restarts = [single.state.length], [single.state.restart_count]
        if multi is not None:
            multi.update_regions(candidate, observed, region_ids)
            lengths = [r.state.length for r in multi.regions]
            restarts = [r.state.restart_count for r in multi.regions]
        x, y = torch.cat((x, candidate)), torch.cat((y, observed))
        history.append(
            {
                "evaluations": len(x),
                "regret": max(0.0, -y.max().item()),
                "observed": observed.flatten().tolist(),
                "fit_and_propose_seconds": seconds,
                "region_counts": counts,
                "region_lengths": lengths,
                "region_restarts": restarts,
            }
        )
    return {
        "initial_sha256": initial_hash,
        "initial_regret": max(0.0, -initial_best),
        "history": history,
        "candidate_trace_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
    }


def run(job):
    name, method, seed, steps = job
    torch.set_num_threads(1)
    row = {"problem": name, "method": method, "seed": seed}
    with threadpool_limits(1):
        try:
            return {**row, "status": "ok", **trajectory(name, method, seed, steps)}
        except (RuntimeError, ValueError, ArithmeticError) as error:
            return {**row, "status": "error", "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 125)))
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.steps < 1 or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique seeds and positive steps and workers.")
    if any(not 0 <= seed < 1_000_000 for seed in args.seeds):
        parser.error("Seeds must lie in [0, 1000000).")
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    requirements = Path(__file__).resolve().parents[1] / "requirements"
    lock = requirements / "requirements-linux-x86_64-py312.lock"
    manifest = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("torch", "botorch", "gpytorch")},
        "device": "cpu",
        "dtype": "float64",
        "workers": args.workers,
        "numeric_threads": 1,
        "problems": PROBLEMS,
        "methods": METHODS,
        "seeds": args.seeds,
        "initial": INITIAL,
        "q": Q,
        "steps": args.steps,
        "regions": REGIONS,
        "posterior_pool_total": POOL,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [
        (name, method, seed, args.steps)
        for seed in args.seeds
        for name in PROBLEMS
        for method in METHODS
    ]
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.output / "results.jsonl").open("x", buffering=1) as out,
    ):
        for row in pool.imap(run, jobs, chunksize=1):
            out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
