"""Closed-loop comparisons using only observed responses for candidate selection."""

import json

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import InputPerturbation
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.objectives import ChanceConstraint, Expectation
from robotorchan.uq import FunctionalVarianceReduction, sobol_first_order_coefficients


def response(x):
    return x[..., 0] + x[..., 1].square()


def sobol_run():
    grid = torch.cartesian_prod(
        torch.linspace(0, 1, 9, dtype=torch.double),
        torch.linspace(0, 1, 9, dtype=torch.double),
    )
    rows = []
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)
        initial = torch.randperm(len(grid), generator=generator)[:5]
        design = torch.quasirandom.SobolEngine(4, scramble=True, seed=seed).draw(
            32, dtype=torch.double
        )
        a, b = design.chunk(2, dim=-1)
        mixed = torch.stack((b[:, 0], a[:, 1]), dim=-1)
        points = torch.cat((a, b, mixed))
        for strategy in ("functional", "variance", "random"):
            model = SingleTaskGP(grid[initial], response(grid[initial]).unsqueeze(-1)).eval()
            available = torch.ones(len(grid), dtype=torch.bool)
            available[initial] = False
            rng = torch.Generator().manual_seed(seed + 100)
            for step in range(7):
                with torch.no_grad():
                    aa, bb, cc = model.posterior(points).mean.flatten().chunk(3)
                    pooled = torch.cat((aa, bb))
                    estimate = ((bb - pooled.mean()) * (cc - aa)).mean()
                    estimate = estimate / pooled.var(unbiased=False)
                    rows.append(
                        {
                            "seed": seed,
                            "strategy": strategy,
                            "observations": step + 5,
                            "error": abs(float(estimate) - 15 / 31),
                        }
                    )
                    if step == 6:
                        break
                    posterior = model.posterior(grid)
                    if strategy == "functional":
                        weights = sobol_first_order_coefficients(aa, bb, cc)
                        acquisition = FunctionalVarianceReduction(model, points, weights)
                        scores = acquisition(grid.unsqueeze(-2))
                    elif strategy == "variance":
                        scores = posterior.variance.flatten()
                    else:
                        scores = torch.rand(len(grid), generator=rng)
                    index = scores.masked_fill(~available, -torch.inf).argmax()
                    available[index] = False
                    point = grid[index].reshape(1, 2)
                    model = model.condition_on_observations(
                        point, response(point).reshape(1, 1)
                    ).eval()
    return rows


def outputs(x):
    return torch.cat((x, x.square()), dim=-1)


def chance_run():
    grid = torch.linspace(0.1, 0.9, 41, dtype=torch.double).unsqueeze(-1)
    offsets = torch.linspace(-0.1, 0.1, 9, dtype=torch.double).unsqueeze(-1)
    validation = torch.linspace(-0.1, 0.1, 1001, dtype=torch.double)
    risk = ChanceConstraint(0.64, 0.1, temperature=0.03)

    def scenario_constraint(samples):
        return risk(samples[..., 1]).unsqueeze(-1)

    rows = []
    for seed in range(8):
        initial = torch.randperm(10, generator=torch.Generator().manual_seed(seed))[:3]
        for strategy in ("chance", "nominal", "random"):
            x = grid[initial].clone()
            rng = torch.Generator().manual_seed(seed + 100)
            available = torch.ones(len(grid), dtype=torch.bool)
            available[initial] = False
            for step in range(7):
                scenarios = x + validation
                feasible = (scenarios.square() > 0.64).double().mean(-1) <= 0.1
                best = float(x[feasible].max()) if feasible.any() else None
                rows.append(
                    {
                        "seed": seed,
                        "strategy": strategy,
                        "observations": len(x),
                        "best_feasible": best,
                        "violations": int((~feasible).sum()),
                    }
                )
                if step == 6:
                    break
                if strategy == "random":
                    scores = torch.rand(len(grid), generator=rng)
                else:
                    robust = strategy == "chance"
                    transform = InputPerturbation(perturbation_set=offsets) if robust else None
                    model = SingleTaskGP(x, outputs(x), input_transform=transform).eval()
                    if robust:
                        objective = GenericMCObjective(
                            lambda samples, X=None: Expectation()(samples[..., 0]).unsqueeze(-1)
                        )
                        constraints = [scenario_constraint]
                    else:
                        objective = GenericMCObjective(lambda samples, X=None: samples[..., 0])
                        constraints = [lambda samples: samples[..., 1] - 0.64]
                    acquisition = qLogExpectedImprovement(
                        model,
                        best_f=x.max(),
                        sampler=SobolQMCNormalSampler(torch.Size([32]), seed=seed + step),
                        objective=objective,
                        constraints=constraints,
                    )
                    with torch.no_grad():
                        scores = acquisition(grid.unsqueeze(-2))
                index = scores.masked_fill(~available, -torch.inf).argmax()
                available[index] = False
                x = torch.cat((x, grid[index].reshape(1, 1)))
    return rows


if __name__ == "__main__":
    print(json.dumps({"sobol_learning": sobol_run(), "chance_bo": chance_run()}, indent=2))
