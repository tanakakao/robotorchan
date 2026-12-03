"""Compare safe BO policies on the existing one-dimensional notebook fixture."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
from botorch.acquisition.analytic import PosteriorMean
from botorch.acquisition.monte_carlo import qSimpleRegret
from botorch.sampling.normal import SobolQMCNormalSampler
from threadpoolctl import threadpool_limits

from robotorchan.optim import SafeBOWorkflow
from robotorchan.optim.backends.sampling import sample_candidate_batches
from robotorchan.semantics import ContinuousConstraint, SafetySpecification

from .turbo_comparison import fit

METHODS = ("posterior_mean_filter", "confidence_filter", "safe_expansion")
BATCHES = (1, 2)
INITIAL = (0.05, 0.10, 0.15)
POOL, BUDGET, BETA = 256, 8, 4.0


def objective(x):
    return -(x - 0.8).square()


def constraint(x):
    return x - 0.65 + 0.10 * torch.sin(8 * x)


def mean_filtered(acquisition, safety_model, bounds, q, seed):
    if q == 1:
        pool = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed).draw(POOL).to(bounds)
        candidates = pool.unsqueeze(-2)
    else:
        candidates = sample_candidate_batches(bounds, POOL, q, seed=seed)
    with torch.no_grad():
        acceptable = (safety_model.posterior(candidates).mean <= 0).all(dim=(-2, -1))
        if not acceptable.any():
            return None
        choices = candidates[acceptable]
        return choices[acquisition(choices).argmax()]


def trajectory(method, q, seed):
    x = torch.tensor(INITIAL, dtype=torch.double).unsqueeze(-1)
    bounds = x.new_tensor([[0.0], [1.0]])
    y, g = objective(x), constraint(x)
    best = initial_best = y.max().item()
    workflow = SafeBOWorkflow(
        SafetySpecification((ContinuousConstraint(0, 0.0),), x, g, beta=BETA), bounds
    )
    history = []
    stop = None
    for step in range(BUDGET // q):
        step_seed = seed * 1009 + step
        torch.manual_seed(step_seed)
        safety = fit(x, g)
        if method == "safe_expansion":
            acquisition = None
        else:
            model = fit(x, y)
            acquisition = (
                PosteriorMean(model)
                if q == 1
                else qSimpleRegret(
                    model, sampler=SobolQMCNormalSampler(torch.Size([64]), seed=step_seed)
                )
            )
        if method == "posterior_mean_filter":
            candidate = mean_filtered(acquisition, safety, bounds, q, step_seed)
        else:
            try:
                candidate = workflow.ask(
                    safety,
                    mode="expansion" if method == "safe_expansion" else "objective",
                    acq_function=acquisition,
                    num_samples=POOL,
                    q=q,
                    seed=step_seed,
                )
            except RuntimeError as exc:
                if not str(exc).startswith("No posterior-safe candidate"):
                    raise
                candidate = None
        if candidate is None:
            stop = "empty_eligible_pool"
            break
        if (
            candidate.shape != (q, 1)
            or not ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()
        ):
            raise ValueError("Candidate violates shape or bounds.")
        proposal_y, proposal_g = objective(candidate), constraint(candidate)
        if method != "posterior_mean_filter":
            workflow.tell(candidate, proposal_g)
        x, y, g = torch.cat((x, candidate)), torch.cat((y, proposal_y)), torch.cat((g, proposal_g))
        feasible = proposal_g <= 0
        if feasible.any():
            best = max(best, proposal_y[feasible].max().item())
        history.append(
            {
                "candidates": candidate.detach().flatten().tolist(),
                "objectives": proposal_y.detach().flatten().tolist(),
                "constraints": proposal_g.detach().flatten().tolist(),
                "best_safe_objective": best,
            }
        )
    return {
        "status": "stopped" if stop else "ok",
        "stop": stop,
        "initial_best": initial_best,
        "history": history,
    }


def run(job):
    method, q, seed = job
    row = {"method": method, "q": q, "seed": seed}
    torch.set_num_threads(1)
    with threadpool_limits(1):
        try:
            return {**row, **trajectory(method, q, seed)}
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            return {**row, "status": "error", "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(100, 125)))
    parser.add_argument("--workers", type=int, default=3)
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
        "methods": METHODS,
        "q": BATCHES,
        "seeds": args.seeds,
        "initial_x": INITIAL,
        "proposal_budget": BUDGET,
        "pool_size": POOL,
        "beta": BETA,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(m, q, s) for s in args.seeds for q in BATCHES for m in METHODS]
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.output / "results.jsonl").open("x", buffering=1) as out,
    ):
        for row in pool.imap(run, jobs, chunksize=1):
            out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
