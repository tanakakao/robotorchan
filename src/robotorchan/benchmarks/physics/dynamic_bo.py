"""Paired dynamic BO pilot with physical mean and delayed observations."""

from time import perf_counter

import torch
from torch import Tensor

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.physics.means import PhysicsMean

METHODS = ("dynamic_bo", "physical_dynamic_bo")
SCENARIOS = ("aligned", "biased", "opposite")


def run_physical_dynamic_bo(
    *,
    scenario: str,
    seed: int,
    rounds: int = 8,
    num_candidates: int = 21,
    delay: float = 0.1,
) -> list[dict]:
    """Compare causal policies at identical decision times and evaluation budgets.

    Each policy receives the same initial observations and round-specific
    noise. The objective and regret oracle are unavailable to acquisition
    scoring. The physical law is fixed before the experiment. Known
    observation variance and initialized GP hyperparameters are held fixed.
    Delayed outcomes are retained but hidden by the existing dynamic GP.
    """
    if scenario not in SCENARIOS or rounds < 2 or num_candidates < 3 or not 0 <= delay <= 0.5:
        raise ValueError("Invalid physical dynamic BO benchmark settings.")
    rng = torch.Generator().manual_seed(seed)
    grid = torch.linspace(0, 1, num_candidates, dtype=torch.double)
    times = torch.linspace(0.25, 1.0, rounds, dtype=grid.dtype)
    initial = torch.stack(
        (grid.new_tensor([0.0, 0.05, 0.1]), torch.rand(3, generator=rng, dtype=grid.dtype)),
        dim=-1,
    )
    noise_std = 0.015
    noise = noise_std * torch.randn(3 + rounds, generator=rng, dtype=grid.dtype)

    def truth(z: Tensor) -> Tensor:
        t, x = z.unbind(-1)
        center = 0.2 + 0.6 * t
        return -(x - center).square() + 0.03 * torch.sin(10 * x)

    def law(z: Tensor) -> Tensor:
        t, x = z.unbind(-1)
        center = 0.2 + 0.6 * t
        if scenario == "biased":
            center = 0.35 + 0.3 * t
        elif scenario == "opposite":
            center = 0.8 - 0.6 * t
        return -(x - center).square()

    rows = []
    for method in METHODS:
        x = initial.clone()
        y = (truth(x) + noise[:3])[:, None]
        arrivals = initial[:, 0].clone()
        regrets = []
        selected = []
        available_counts = []
        start = perf_counter()
        for step, t in enumerate(times):
            decision = float(t)
            available_counts.append(int((arrivals <= t).sum()))
            model = make_dynamic_gp(
                x,
                y,
                decision_time=decision,
                available_times=arrivals,
                train_Yvar=torch.full_like(y, noise_std**2),
                time_lengthscale=0.3,
                mean_module=PhysicsMean(law) if method == "physical_dynamic_bo" else None,
                outcome_transform=None,
            ).eval()
            pool = torch.stack((t.expand_as(grid), grid), dim=-1)
            acq = make_dynamic_acquisition(model, method="ei", reference_X=pool)
            with torch.no_grad():
                index = acq(pool[:, None]).argmax()
                candidate = pool[index].unsqueeze(0)
                observed = truth(candidate)
                regrets.append(float((truth(pool).max() - observed).item()))
            selected.append(candidate[0].tolist())
            x = torch.cat((x, candidate))
            y = torch.cat((y, (observed + noise[3 + step]).reshape(1, 1)))
            arrivals = torch.cat((arrivals, (t + delay).reshape(1)))
        rows.append(
            {
                "method": method,
                "scenario": scenario,
                "seed": seed,
                "rounds": rounds,
                "num_candidates": num_candidates,
                "delay": delay,
                "initial_points": initial.tolist(),
                "decision_times": times.tolist(),
                "selected_points": selected,
                "available_counts": available_counts,
                "instantaneous_regret": regrets,
                "cumulative_regret": sum(regrets),
                "mean_dynamic_regret": sum(regrets) / rounds,
                "final_dynamic_regret": regrets[-1],
                "seconds": perf_counter() - start,
            }
        )
    return rows
