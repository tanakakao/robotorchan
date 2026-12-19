"""Matched-budget sequential risk learning and chance-constrained optimization."""

import json

import torch
from botorch.models import SingleTaskGP

from robotorchan.objectives import ChanceConstraint, Expectation
from robotorchan.uq import FunctionalVarianceReduction, smooth_risk_coefficients


def response(x):
    return torch.sin(6 * x) + 0.4 * x


def run():
    grid = torch.linspace(0, 1, 41, dtype=torch.double).unsqueeze(-1)
    validation = torch.linspace(0, 1, 4097, dtype=torch.double).unsqueeze(-1)
    truth = float((response(validation) > 0.5).double().mean())
    rows = []
    for seed in range(8):
        initial = torch.randperm(len(grid), generator=torch.Generator().manual_seed(seed))[:4]
        for strategy in ("functional", "variance", "random"):
            generator = torch.Generator().manual_seed(seed + 100)
            model = SingleTaskGP(grid[initial], response(grid[initial])).eval()
            available = torch.ones(len(grid), dtype=torch.bool)
            available[initial] = False
            for step in range(7):
                with torch.no_grad():
                    posterior = model.posterior(grid)
                    estimate = torch.special.ndtr(
                        (posterior.mean.flatten() - 0.5)
                        / posterior.variance.flatten().clamp_min(1e-12).sqrt()
                    ).mean()
                    rows.append(
                        {
                            "strategy": strategy,
                            "seed": seed,
                            "observations": step + 4,
                            "risk_error": abs(float(estimate) - truth),
                        }
                    )
                    if step == 6:
                        break
                    if strategy == "functional":
                        weights = smooth_risk_coefficients(
                            posterior.mean.flatten(), 0.5, 0.15
                        )
                        acquisition = FunctionalVarianceReduction(model, grid, weights)
                        scores = acquisition(grid.unsqueeze(-2))
                    elif strategy == "variance":
                        scores = posterior.variance.flatten()
                    else:
                        scores = torch.rand(len(grid), generator=generator)
                    index = scores.masked_fill(~available, -torch.inf).argmax()
                    available[index] = False
                    point = grid[index].reshape(1, 1)
                    model = model.condition_on_observations(point, response(point)).eval()
    return rows


def robust_run():
    grid = torch.linspace(0.1, 0.9, 81, dtype=torch.double)
    offsets = torch.linspace(-0.1, 0.1, 101, dtype=torch.double)
    scenarios = grid[:, None] + offsets
    objective = Expectation()(scenarios)
    constraint = ChanceConstraint(0.8, 0.1)(scenarios)
    rows = []
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)
        for strategy in ("chance", "nominal", "random"):
            available = torch.ones(len(grid), dtype=torch.bool)
            observed = []
            for step in range(10):
                if strategy == "chance":
                    score = objective.masked_fill(constraint > 0, -torch.inf)
                elif strategy == "nominal":
                    score = grid.masked_fill(grid > 0.8, -torch.inf)
                else:
                    score = torch.rand(len(grid), generator=generator)
                index = score.masked_fill(~available, -torch.inf).argmax()
                available[index] = False
                observed.append(index)
                candidates = torch.stack(observed)
                feasible = candidates[constraint[candidates] <= 0]
                best = float(objective[feasible].max()) if len(feasible) else None
                rows.append(
                    {
                        "strategy": strategy,
                        "seed": seed,
                        "observations": step + 1,
                        "best_feasible": best,
                    }
                )
    return rows


if __name__ == "__main__":
    print(json.dumps({"risk_learning": run(), "oracle_robust_reference": robust_run()}, indent=2))
