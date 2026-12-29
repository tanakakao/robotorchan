"""Paired finite-pool optimization of the Phase 17 synthetic firing objective."""

import argparse
import json
from pathlib import Path

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from campaign import objective_data
from gpytorch.kernels import RBFKernel, ScaleKernel

from robotorchan.functional import FunctionalData, make_functional_input_gp
from robotorchan.models import SingleTaskGP

INITIAL = 8


def compare(seed, budget):
    grid = torch.linspace(0, 1, 33, dtype=torch.double)
    controls, kelvin, loss, _, feasible = objective_data(seed, grid, "firing")
    profiles = (kelvin - 800) / 400
    feasible_ids = torch.where(feasible)[0].tolist()
    if len(feasible_ids) < INITIAL + budget:
        raise ValueError(f"Insufficient feasible profiles at seed {seed}")
    optimum = float(loss[feasible].min())
    rows = []
    for method in ("control_default", "control_isotropic", "functional_l2"):
        torch.manual_seed(seed)
        seen = feasible_ids[:INITIAL]
        pool = feasible_ids[INITIAL:]
        regret = []
        for step in range(budget + 1):
            utility = -loss[seen, None]
            regret.append(-float(utility.max()) - optimum)
            if step == budget:
                break
            if method == "functional_l2":
                model = make_functional_input_gp(FunctionalData(grid, profiles[seen]), utility)
                query = profiles[pool]
            else:
                kwargs = {}
                if method == "control_isotropic":
                    kwargs["covar_module"] = ScaleKernel(RBFKernel())
                model = SingleTaskGP(controls[seen], utility, **kwargs)
                query = controls[pool]
            model.fit(optimizer_kwargs={"options": {"maxiter": 25}})
            acq = qLogExpectedImprovement(
                model,
                best_f=utility.max(),
                sampler=SobolQMCNormalSampler(torch.Size([256]), seed=seed * 100 + step),
            )
            with torch.no_grad():
                scores = acq(query[:, None])
            if not scores.isfinite().all():
                raise ValueError(f"Invalid acquisition at seed {seed}, step {step}")
            seen.append(pool.pop(int(scores.argmax())))
        rows.append(
            dict(
                seed=seed,
                method=method,
                pool_size=len(feasible_ids),
                optimal_loss=optimum,
                selected=seen,
                regret=regret,
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seeds < 1 or args.budget < 1:
        parser.error("Seeds and budget must be positive")
    torch.set_num_threads(1)
    records = [row for seed in range(args.seeds) for row in compare(seed, args.budget)]
    args.output.write_text(json.dumps(records, allow_nan=False) + "\n", encoding="utf-8")
