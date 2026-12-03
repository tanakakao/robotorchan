"""Compare multi-fidelity policies with a common paid target-fidelity budget."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from botorch.acquisition.analytic import LogExpectedImprovement, PosteriorMean
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.acquisition.knowledge_gradient import qMultiFidelityKnowledgeGradient
from botorch.acquisition.utils import project_to_target_fidelity
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskMultiFidelityGP as BoTorchMultiFidelityGP
from botorch.models.deterministic import GenericDeterministicModel
from botorch.optim import optimize_acqf, optimize_acqf_mixed
from gpytorch.mlls import ExactMarginalLogLikelihood
from threadpoolctl import threadpool_limits

from robotorchan.benchmarks.multifidelity_problems import (
    multifidelity_oscillatory,
    multifidelity_quadratic,
)
from robotorchan.models import SingleTaskMultiFidelityGP
from robotorchan.workflow import CostBudget

PROBLEMS = {
    "quadratic": multifidelity_quadratic,
    "oscillatory": multifidelity_oscillatory,
}
METHODS = ("target_sobol", "target_logei", "mfkg_uniform", "mfkg_cost", "botorch_mfkg_cost")
# The benchmark costs 0.325 and 1.0. Integer units keep budget accounting exact.
UNITS = 40
FIDELITIES = {0.5: 13, 1.0: 40}
N_INITIAL_DESIGNS = 3
ONLINE_UNITS = 160
FANTASIES = 4
OPTIMIZER = {"q": 1, "num_restarts": 2, "raw_samples": 12}
TARGET = {1: 1.0}


def initial(seed):
    engine = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed)
    points = engine.draw(N_INITIAL_DESIGNS + ONLINE_UNITS // UNITS, dtype=torch.double)
    x = points[:N_INITIAL_DESIGNS].repeat(len(FIDELITIES), 1)
    levels = x.new_tensor(list(FIDELITIES)).repeat_interleave(N_INITIAL_DESIGNS).unsqueeze(-1)
    return torch.cat((x, levels), dim=-1), points[N_INITIAL_DESIGNS:]


def evaluation_units(problem, x):
    return round(float(problem.evaluate_cost(x).item()) * UNITS)


def fit(method, x, y):
    cls = BoTorchMultiFidelityGP if method == "botorch_mfkg_cost" else SingleTaskMultiFidelityGP
    model = cls(x, y, train_Yvar=y.new_full(y.shape, 1e-6), data_fidelities=[1])
    if method == "botorch_mfkg_cost":
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    else:
        model.fit()
    return model.eval()


def propose(problem, method, model, best_target, affordable, seed, terminal):
    options = {"maxiter": 35, "seed": seed}
    kwargs = {"bounds": problem.bounds, "options": options, **OPTIMIZER}
    if terminal or method == "target_logei":
        acquisition = (
            PosteriorMean(model) if terminal else LogExpectedImprovement(model, best_f=-best_target)
        )
        return optimize_acqf(acquisition, fixed_features=TARGET, **kwargs)[0]

    utility = None
    if method in {"mfkg_cost", "botorch_mfkg_cost"}:
        cost = GenericDeterministicModel(problem.evaluate_cost)
        utility = InverseCostWeightedUtility(cost_model=cost)
    _, current = optimize_acqf(PosteriorMean(model), fixed_features=TARGET, **kwargs)
    acquisition = qMultiFidelityKnowledgeGradient(
        model,
        num_fantasies=FANTASIES,
        current_value=current,
        cost_aware_utility=utility,
        project=partial(project_to_target_fidelity, d=problem.dimension, target_fidelities=TARGET),
    )
    return optimize_acqf_mixed(
        acquisition, fixed_features_list=[{1: level} for level in affordable], **kwargs
    )[0]


def trajectory(name, method, seed):
    problem = PROBLEMS[name]()
    x, sobol_points = initial(seed)
    y = problem.evaluate_truth(x)
    initial_cost = sum(evaluation_units(problem, point) for point in x.split(1))
    initial_best = best = float(y[x[:, 1] == 1.0].min().item())
    initial_hash = hashlib.sha256(torch.cat((x, y), dim=-1).numpy().tobytes()).hexdigest()
    budget = CostBudget(total=initial_cost + ONLINE_UNITS, spent=initial_cost)
    budget.reserve("terminal", UNITS)
    steps = []

    def evaluate(terminal, affordable):
        nonlocal x, y, best
        step = len(steps)
        iteration_seed = seed * 1009 + step
        torch.manual_seed(iteration_seed)
        start = perf_counter()
        if method == "target_sobol":
            candidate = torch.cat((sobol_points[step : step + 1], x.new_ones((1, 1))), dim=-1)
        else:
            model = fit(method, x, -y)
            candidate = propose(problem, method, model, best, affordable, iteration_seed, terminal)
        seconds = perf_counter() - start
        if (
            candidate.shape != (1, 2)
            or not (torch.isfinite(candidate) & (candidate >= 0) & (candidate <= 1)).all()
        ):
            raise ValueError("Candidate violates shape or bounds.")
        design, level = candidate[0].tolist()
        if level not in affordable:
            raise ValueError(f"Unexpected or unaffordable fidelity {level}")
        cost = evaluation_units(problem, candidate)
        if cost != FIDELITIES[level]:
            raise ValueError("Unexpected evaluation cost.")
        identifier = "terminal" if terminal else str(step)
        if not terminal:
            budget.reserve(identifier, cost)
        observed = problem.evaluate_truth(candidate)
        budget.settle(identifier, cost)
        x, y = torch.cat((x, candidate)), torch.cat((y, observed))
        if level == 1.0:
            best = min(best, observed.item())
        steps.append(
            {
                "design": design,
                "fidelity": level,
                "objective": observed.item(),
                "cost_units": cost,
                "online_spent_units": int(budget.spent) - initial_cost,
                "best_observed_target": best,
                "terminal": terminal,
                "fit_and_propose_seconds": seconds,
            }
        )

    levels = (1.0,) if method.startswith("target_") else tuple(FIDELITIES)
    while affordable := [level for level in levels if budget.can_afford(FIDELITIES[level])]:
        evaluate(False, affordable)
    evaluate(True, [1.0])
    return {
        "initial_sha256": initial_hash,
        "initial_cost_units": initial_cost,
        "initial_best_target": initial_best,
        "steps": steps,
    }


def run(job):
    name, method, seed = job
    row = {"problem": name, "method": method, "seed": seed}
    torch.set_num_threads(1)
    with threadpool_limits(1):
        try:
            return {**row, "status": "ok", **trajectory(name, method, seed)}
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            return {**row, "status": "error", "error": str(exc)}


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
        "problems": list(PROBLEMS),
        "methods": METHODS,
        "seeds": args.seeds,
        "initial_designs_per_fidelity": N_INITIAL_DESIGNS,
        "online_budget_units": ONLINE_UNITS,
        "cost_units_per_unit": UNITS,
        "fidelity_cost_units": FIDELITIES,
        "fantasies": FANTASIES,
        "optimizer": {**OPTIMIZER, "maxiter": 35},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(p, m, seed) for seed in args.seeds for p in PROBLEMS for m in METHODS]
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.output / "results.jsonl").open("x", buffering=1) as out,
    ):
        for row in pool.imap(run, jobs, chunksize=1):
            out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
