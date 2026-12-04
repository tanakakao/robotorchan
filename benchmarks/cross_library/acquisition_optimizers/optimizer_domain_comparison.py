"""Benchmark fixed acquisitions under explicit mixed and constrained domains."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
import sys
from copy import deepcopy
from importlib.metadata import version
from itertools import product
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from botorch.acquisition.analytic import PosteriorMean
from botorch.acquisition.monte_carlo import qSimpleRegret
from botorch.models.transforms.input import Normalize
from botorch.optim import optimize_acqf as botorch_optimize
from botorch.optim import optimize_acqf_mixed as botorch_mixed
from botorch.sampling.normal import SobolQMCNormalSampler
from threadpoolctl import threadpool_limits

from robotorchan.benchmarks.mixed_problems import mixed_quadratic
from robotorchan.models import MixedSingleTaskGP
from robotorchan.optim import CandidateConstraints, MixedVariableSpace, optimize_acqf
from robotorchan.optim.backends.sampling import sample_mixed_candidate_batches
from robotorchan.optim.constraints.evaluation import candidate_constraint_violation

CASES = ("continuous_linear", "mixed_box", "mixed_linear")
BATCH_SIZES = (1, 4)
METHODS = ("botorch", "robotorchan_botorch", "random", "sobol", "de", "ga")
N_TRAIN = 32
RESTARTS = 3
RAW_SAMPLES = 32
MAX_ITER = 35
QMC_SAMPLES = 64
TOLERANCE = 1e-7
BACKEND_OPTIONS = {
    "random": {"num_samples": 256},
    "sobol": {"num_samples": 256},
    "de": {"options": {"maxiter": 12, "popsize": 5, "polish": False}},
    "ga": {"population_size": 32, "generations": 8},
    "pso": {"swarm_size": 32, "iterations": 8},
}


def methods_for(case):
    return (*METHODS, "pso") if case == "continuous_linear" else METHODS


def fixed_model(seed, mixed, make_continuous):
    torch.manual_seed(seed)
    if not mixed:
        model, bounds, _ = make_continuous(5, n_train=N_TRAIN, seed=seed)
        return model, bounds, None, None
    problem = mixed_quadratic()
    bounds = problem.bounds
    space = MixedVariableSpace(bounds, integer_dims=(1,), categorical_values={2: (0, 1, 2)})
    train_x = sample_mixed_candidate_batches(space, N_TRAIN, seed=seed).squeeze(-2)
    train_y = -problem.evaluate_truth(train_x)
    model = MixedSingleTaskGP(
        train_x, train_y, cat_dims=[2], input_transform=Normalize(3, bounds=bounds, indices=[0, 1])
    )
    model.fit()
    model.eval()
    assignments = [{1: n, 2: c} for n, c in product(range(5), range(3))]
    return model, bounds, space, assignments


def constraint_for(case, bounds):
    inequalities = {
        "continuous_linear": (torch.tensor([0, 1]), bounds.new_tensor([-1.0, -1.0]), -1.0),
        "mixed_linear": (torch.tensor([0]), bounds.new_tensor([-1.0]), -0.55),
    }
    if case == "mixed_box":
        return CandidateConstraints()
    return CandidateConstraints(inequality_constraints=(inequalities[case],))


def optimize(method, acquisition, q, seed, bounds, space, assignments, constraints):
    if method in ("botorch", "robotorchan_botorch"):
        options = dict(
            num_restarts=RESTARTS,
            raw_samples=RAW_SAMPLES,
            options={"maxiter": MAX_ITER, "seed": seed},
        )
        if method == "robotorchan_botorch":
            backend = {"fixed_features_list": assignments} if space is not None else None
            return optimize_acqf(
                acquisition,
                bounds,
                q,
                optimizer="botorch",
                constraints=constraints,
                variable_space=space,
                optimizer_options=backend,
                **options,
            )
        inequalities = list(constraints.inequality_constraints) or None
        if space is not None:
            return botorch_mixed(
                acquisition,
                bounds,
                q,
                fixed_features_list=assignments,
                inequality_constraints=inequalities,
                **options,
            )
        return botorch_optimize(
            acquisition, bounds, q, inequality_constraints=inequalities, **options
        )
    return optimize_acqf(
        acquisition,
        bounds,
        q,
        optimizer=method,
        seed=seed,
        variable_space=space,
        constraints=constraints,
        optimizer_options=BACKEND_OPTIONS[method],
    )


def candidate_metrics(candidate, bounds, q, space, constraints):
    if candidate.shape != (q, bounds.shape[-1]) or not torch.isfinite(candidate).all():
        raise ValueError("Non-finite candidate or unexpected batch shape.")
    box_violation = (bounds[0] - candidate).clamp_min(0) + (candidate - bounds[1]).clamp_min(0)
    violation = candidate_constraint_violation(candidate, constraints) + box_violation.sum()
    discrete_valid = True
    if space is not None:
        integers = candidate[:, space.integer_dims]
        discrete_valid = bool((integers == integers.round()).all()) and all(
            bool(torch.isin(candidate[:, dim], bounds.new_tensor(values)).all())
            for dim, values in space.categorical_values.items()
        )
    return bool(violation <= TOLERANCE) and discrete_valid, float(violation), discrete_valid


def run_seed(job):
    # These reusable fixtures live one level above the cross-library scripts.
    from high_dimensional.high_dimensional_acqf_optimization import make_problem

    from acquisition_optimizers import CountedAcquisition

    seed, cases = job
    torch.set_num_threads(1)
    rows = []
    fixtures = {}
    with threadpool_limits(1):
        for case in cases:
            mixed = case != "continuous_linear"
            if mixed not in fixtures:
                fixtures[mixed] = fixed_model(seed, mixed, make_problem)
            model, bounds, space, assignments = fixtures[mixed]
            constraints = constraint_for(case, bounds)
            warmup = model.train_inputs[0][: max(BATCH_SIZES)].detach()
            # Normalized training coordinates are internal to the model.
            if mixed:
                warmup = sample_mixed_candidate_batches(space, max(BATCH_SIZES), seed=seed).squeeze(
                    -2
                )
            for q in BATCH_SIZES:
                base_acq = (
                    PosteriorMean(model)
                    if q == 1
                    else qSimpleRegret(
                        model, sampler=SobolQMCNormalSampler(torch.Size([QMC_SAMPLES]), seed=seed)
                    )
                )
                for method in methods_for(case):
                    row = {
                        "suite": "optimizer",
                        "task": f"{case}_q{q}",
                        "case": case,
                        "method": method,
                        "seed": seed,
                        "q": q,
                        "dimension": bounds.shape[-1],
                        "n_train": N_TRAIN,
                        "search": "greedy_pending"
                        if mixed and q > 1 and method in ("botorch", "robotorchan_botorch")
                        else "joint",
                    }
                    counted = CountedAcquisition(deepcopy(base_acq))
                    with torch.no_grad():
                        counted(warmup[:q].unsqueeze(0))
                    counted.evaluations = 0
                    counted.point_evaluations = 0
                    torch.manual_seed(seed)
                    start = perf_counter()
                    try:
                        candidate, _ = optimize(
                            method, counted, q, seed, bounds, space, assignments, constraints
                        )
                        elapsed = perf_counter() - start
                        calls = counted.evaluations
                        feasible, violation, discrete = candidate_metrics(
                            candidate, bounds, q, space, constraints
                        )
                        row.update(
                            feasible=int(feasible),
                            constraint_violation=violation,
                            discrete_valid=int(discrete),
                            evaluations=calls,
                            point_evaluations=counted.point_evaluations,
                            candidate=candidate.tolist(),
                            optimization_seconds=elapsed,
                        )
                        if not feasible:
                            row["status"] = "infeasible"
                        else:
                            if q > 1:
                                counted.set_X_pending(None)
                            with torch.no_grad():
                                value = counted(candidate.unsqueeze(0)).item()
                            if not isfinite(value):
                                raise ValueError("Final joint acquisition value is non-finite.")
                            row.update(status="ok", acquisition_value=value)
                    except (ValueError, RuntimeError, ArithmeticError) as exc:
                        row.update(
                            status="optimizer_error",
                            error=str(exc),
                            evaluations=row.get("evaluations", counted.evaluations),
                            point_evaluations=row.get(
                                "point_evaluations", counted.point_evaluations
                            ),
                            optimization_seconds=perf_counter() - start,
                        )
                    rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 125)))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(set(args.cases)) != len(args.cases)
        or (len(set(args.seeds)) != len(args.seeds) or any(not 0 < s < 2**32 for s in args.seeds))
    ):
        parser.error("Use a positive worker count, unique cases and unique positive 32-bit seeds.")
    here = Path(__file__).resolve()
    root = here.parents[3]
    sys.path.insert(0, str(here.parents[2]))
    lock = here.parents[1] / "requirements" / "requirements-linux-x86_64-py312.lock"
    config = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("torch", "gpytorch", "botorch", "scipy")},
        "dtype": "float64",
        "device": "cpu",
        "numerical_threads": 1,
        "workers": args.workers,
        "seeds": args.seeds,
        "cases": args.cases,
        "q": BATCH_SIZES,
        "methods": {case: methods_for(case) for case in args.cases},
        "n_train": N_TRAIN,
        "constraints": {"continuous_linear": "x0 + x1 <= 1", "mixed_linear": "x0 <= 0.55"},
        "num_restarts": RESTARTS,
        "raw_samples": RAW_SAMPLES,
        "botorch_maxiter": MAX_ITER,
        "qmc_samples": QMC_SAMPLES,
        "feasibility_tolerance": TOLERANCE,
        "backend_options": BACKEND_OPTIONS,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool, (args.output_dir / "results.jsonl").open("x") as out:
        for rows in pool.imap(run_seed, [(s, args.cases) for s in args.seeds], chunksize=1):
            for row in rows:
                out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
