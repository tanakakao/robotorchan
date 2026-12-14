"""Budget-matched finite-domain multi-fidelity BO with physical mean priors."""

from time import perf_counter

import torch
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.acquisition.knowledge_gradient import qMultiFidelityKnowledgeGradient
from botorch.acquisition.utils import project_to_target_fidelity
from botorch.models.cost import AffineFidelityCostModel
from botorch.sampling.normal import SobolQMCNormalSampler
from torch import Tensor

from robotorchan.models.standard.multi_fidelity import SingleTaskMultiFidelityGP
from robotorchan.physics.means import PhysicsMean

METHODS = ("mfkg", "physical_mfkg")
SCENARIOS = ("aligned", "opposite")


def run_physical_mfbo(
    *, scenario: str, seed: int, budget: int = 10, grid_size: int = 9, fantasies: int = 4
) -> list[dict]:
    """Compare native cost-aware KG using fixed hyperparameters and finite fantasies.

    Costs are 2 and 5 for fidelity 0.25 and 1, respectively. The additional
    budget excludes the common initial design. Fantasy terminal decisions
    are restricted to the same target-fidelity grid. No true response is
    used in acquisition scoring or target recommendation.
    """
    if scenario not in SCENARIOS or budget < 2 or grid_size < 3 or fantasies < 2:
        raise ValueError("Invalid physical MFBO benchmark settings.")
    rng = torch.Generator().manual_seed(seed)
    grid = torch.linspace(0, 1, grid_size, dtype=torch.double)
    pool = torch.cartesian_prod(grid, grid.new_tensor([0.25, 1.0]))
    target = pool[1::2]
    cost = AffineFidelityCostModel(fidelity_weights={1: 4.0}, fixed_cost=1.0).to(pool)
    costs = cost(pool).squeeze(-1)
    initial = torch.tensor([0, 1, 2 * (grid_size - 1), 2 * grid_size - 1])
    center = 0.7 if scenario == "aligned" else 0.2

    def truth(z: Tensor) -> Tensor:
        x, fidelity = z.unbind(-1)
        return -(x - 0.7).square() + 0.2 * (1 - fidelity) * (1 + x)

    def law(z: Tensor) -> Tensor:
        x, fidelity = z.unbind(-1)
        return -(x - center).square() + 0.2 * (1 - fidelity) * (1 + x)

    def project(z: Tensor) -> Tensor:
        return project_to_target_fidelity(z, d=2, target_fidelities={1: 1.0})

    optimum = truth(target).max()
    errors = 0.01 * torch.randn(len(pool), generator=rng, dtype=pool.dtype)
    rows = []
    for method in METHODS:
        indices = initial.clone()
        spent = 0
        trace = []
        start = perf_counter()
        while True:
            x = pool[indices]
            y = (truth(x) + errors[indices])[:, None]
            model = SingleTaskMultiFidelityGP(
                x,
                y,
                train_Yvar=torch.full_like(y, 1e-4),
                data_fidelities=[1],
                mean_module=PhysicsMean(law) if method == "physical_mfkg" else None,
                outcome_transform=None,
            ).eval()
            with torch.no_grad():
                means = model.posterior(target).mean.squeeze(-1)
                recommendation = target[means.argmax()]
                recommendation_regret = float(optimum - truth(recommendation))
            available = costs <= budget - spent
            available[indices] = False
            if not available.any():
                break
            # Native one-shot KG evaluated with common terminal grid candidates.
            acq = qMultiFidelityKnowledgeGradient(
                model,
                num_fantasies=fantasies,
                sampler=SobolQMCNormalSampler(torch.Size([fantasies]), seed=seed + len(trace)),
                current_value=means.max(),
                cost_aware_utility=InverseCostWeightedUtility(cost),
                project=project,
            )
            # Approximate terminal optimization by choosing the best fantasy
            # posterior mean on the grid for each individual fantasy.
            query = pool[available][:, None, :]
            with torch.no_grad():
                fantasy_model = model.fantasize(query, sampler=acq.sampler)
                terminal = target.expand(len(query), -1, -1)
                fantasy_means = fantasy_model.posterior(terminal).mean.squeeze(-1)
                best = target[fantasy_means.argmax(dim=-1)].transpose(0, 1)
                augmented = torch.cat((query, best), dim=-2)
                scores = acq(augmented)
            index = available.nonzero().flatten()[scores.argmax()]
            price = int(costs[index].item())
            spent += price
            indices = torch.cat((indices, index.reshape(1)))
            trace.append({"index": int(index), "cost": price, "spent": spent})
        rows.append(
            {
                "method": method,
                "scenario": scenario,
                "seed": seed,
                "budget": budget,
                "grid_size": grid_size,
                "fantasies": fantasies,
                "initial_indices": initial.tolist(),
                "trace": trace,
                "spent": spent,
                "target_recommendation": recommendation.tolist(),
                "recommendation_regret": recommendation_regret,
                "seconds": perf_counter() - start,
            }
        )
    return rows
