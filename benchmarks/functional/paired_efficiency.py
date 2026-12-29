"""Compare robotorchan BO and AL on matched finite pools and measurement budgets."""

import argparse
import json
import math
from pathlib import Path

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition.active_learning.functional import qFunctionalVariance
from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    coordinate_posterior,
    make_functional_output_gp,
)
from robotorchan.models import SingleTaskGP
from robotorchan.objectives import CurveObjective
from robotorchan.optim import make_curve_improvement
from robotorchan.physics.integral import trapezoid_weights


def record(seed, method, goal, trace, choices):
    hit = next((cost for cost, error in trace if error <= goal), None)
    return dict(
        seed=seed, method=method, threshold=goal, first_hit=hit, trace=trace, choices=choices
    )


def fit(model):
    model.fit(optimizer_kwargs={"options": {"maxiter": 25}})


def bo(seed, budget, goal):
    grid = torch.linspace(0, 1, 33, dtype=torch.double)
    x = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(64, dtype=grid.dtype)

    def response(settings):
        center, amplitude = settings.split(1, dim=-1)
        return (0.5 + amplitude) * (-((grid - center) / 0.13).square()).exp()

    y = response(x)
    objective = CurveObjective(grid, response(grid.new_tensor([[0.52, 0.63]]))[0], metric="ise")
    for method in ("scalar_qlogei", "fpca_qlogei"):
        torch.manual_seed(seed)
        seen = list(range(8))
        pool = list(range(8, len(x)))
        trace = []
        for step in range(budget + 1):
            utility = objective(y[seen])
            trace.append([step, -utility.max().item()])
            if step == budget:
                break
            sampler = SobolQMCNormalSampler(torch.Size([256]), seed=1000 * seed + step)
            if method == "scalar_qlogei":
                model = SingleTaskGP(x[seen], utility[:, None])
                fit(model)
                acq = qLogExpectedImprovement(model, best_f=utility.max(), sampler=sampler)
            else:
                model = make_functional_output_gp(
                    x[seen],
                    FunctionalData(grid, y[seen]),
                    basis=FunctionalBasis.fit_fpca(grid, y[seen], 5),
                )
                fit(model)
                acq = make_curve_improvement(model, objective, sampler=sampler)
            with torch.no_grad():
                score = acq(x[pool, None])
            if not score.isfinite().all():
                raise ValueError("Nonfinite BO acquisition")
            seen.append(pool.pop(int(score.argmax())))
        yield record(seed, method, goal, trace, seen[8:])


def area_reduction(model, points, ref, grid, mask, noise):
    """Expected reduction in mean reference-area variance after one masked observation."""
    q = torch.cat((points[:, None], ref.expand(len(points), -1, -1)), dim=1)
    posterior = coordinate_posterior(model, q, grid)
    cov = posterior.distribution.covariance_matrix
    m = len(grid)
    observed = cov[:, :m, :m][:, mask][:, :, mask] + torch.diag(noise[mask].square())
    cross = cov[:, :m, m:][:, mask].reshape(len(points), -1, len(ref), m)
    cross = cross @ trapezoid_weights(grid)
    projected = torch.linalg.solve_triangular(torch.linalg.cholesky(observed), cross, upper=False)
    return projected.square().sum(dim=1).mean(dim=1)


def al(seed, budget, goal):
    grid = torch.linspace(0, 1, 9, dtype=torch.double)
    x = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed).draw(48, dtype=grid.dtype)
    train, ref, test = x[:24], x[24:32], x[32:]
    truth = torch.sin(4 * x + grid) + x.square() * torch.cos(5 * grid)
    noise = 0.02 + 0.06 * grid
    gen = torch.Generator().manual_seed(seed)
    readings = truth[:24] + noise * torch.randn(24, len(grid), generator=gen, dtype=grid.dtype)
    area = CurveObjective(grid, metric="area")
    masks = [torch.ones_like(grid, dtype=torch.bool)]
    masks.extend(torch.arange(len(grid)) % 4 == j for j in range(4))
    costs = [min(1.0, mask.double().mean().item() + 0.05) for mask in masks]
    for method in ("random_partial", "global_ivr", "area_ivr"):
        torch.manual_seed(seed)
        seen = torch.zeros_like(readings, dtype=torch.bool)
        seen[:8] = True
        choices, trace = [], []
        spent = 0.0
        while True:
            rows = seen.any(dim=1)
            data = FunctionalData(
                grid, readings[rows].masked_fill(~seen[rows], torch.nan), mask=seen[rows]
            )
            model = make_functional_output_gp(train[rows], data)
            fit(model)
            with torch.no_grad():
                mean = coordinate_posterior(model, test, grid).mean
                mse = (area(mean) - area(truth[32:])).square().mean().item()
                trace.append([spent, mse])
                actions, scores = [], []
                for k, mask in enumerate(masks):
                    if spent + costs[k] > budget + 1e-9:
                        continue
                    ids = torch.where(~seen[:, mask].any(dim=1))[0]
                    if not len(ids):
                        continue
                    actions.extend((int(i), k) for i in ids)
                    if method == "global_ivr":
                        acq = qFunctionalVariance(
                            model,
                            grid,
                            coordinates=True,
                            reference_points=ref,
                            noise_variance=noise.square(),
                            X_evaluation_mask=mask[None],
                        )
                        scores.extend((acq(train[ids, None]) / costs[k]).tolist())
                    elif method == "area_ivr":
                        gain = area_reduction(model, train[ids], ref, grid, mask, noise)
                        scores.extend((gain / costs[k]).tolist())
            if not actions:
                break
            if method != "random_partial":
                values = grid.new_tensor(scores)
                if not values.isfinite().all():
                    raise ValueError("Nonfinite AL acquisition")
                index = int(values.argmax())
            else:
                index = int(torch.randint(len(actions), (), generator=gen))
            i, k = actions[index]
            choices.append([i, k])
            seen[i, masks[k]] = True
            spent += costs[k]
        yield record(seed, method, goal, trace, choices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--loss-target", type=float, default=0.005)
    parser.add_argument("--area-mse-target", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seeds < 1 or not 1 <= args.budget <= 12:
        parser.error("Use positive seeds and a budget between 1 and 12")
    if not all(math.isfinite(v) and v >= 0 for v in (args.loss_target, args.area_mse_target)):
        parser.error("Targets must be finite and nonnegative")
    torch.set_num_threads(1)
    records = []
    for seed in range(args.seeds):
        records.extend(bo(seed, args.budget, args.loss_target))
        records.extend(al(seed, args.budget, args.area_mse_target))
        print(f"Completed seed {seed}", flush=True)
    args.output.write_text(json.dumps(records, allow_nan=False) + "\n", encoding="utf-8")
