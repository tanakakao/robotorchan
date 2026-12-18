"""Continuous-domain comparison of analytic EI and belief-weighted pathwise EI."""

from time import perf_counter

import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.optim import optimize_acqf
from torch import Tensor

from robotorchan.acquisition.colabo import make_colabo_acquisition
from robotorchan.models.standard.single_task import SingleTaskGP

METHODS = ("bo", "pathwise_neutral", "colabo")
SCENARIOS = ("aligned", "opposite")


def _objective(x: Tensor) -> Tensor:
    return -(x[..., 0] - 0.75).square()


def run_continuous_colabo(
    *,
    scenario: str,
    seed: int,
    rounds: int = 3,
    num_samples: int = 16,
) -> list[dict]:
    """Compare policies on a continuous box with a known exact optimum.

    Neutral and weighted pathwise policies share random seeds and optimizer
    budgets. The objective is noiseless; a small fixed GP nugget is used.
    """
    if scenario not in SCENARIOS or rounds < 1 or num_samples < 1:
        raise ValueError("Invalid continuous benchmark settings.")
    rng = torch.Generator().manual_seed(seed)
    initial = torch.rand(3, 1, generator=rng, dtype=torch.double)
    bounds = initial.new_tensor([[0.0], [1.0]])
    center = 0.75 if scenario == "aligned" else 0.15

    def belief(z: Tensor) -> Tensor:
        return -12 * (z[..., 0] - center).square()

    rows = []
    for method in METHODS:
        x = initial.clone()
        y = _objective(x).unsqueeze(-1)
        curve = [float(-y.max())]
        cumulative = 0.0
        ess = []
        start = perf_counter()
        for step in range(rounds):
            model = SingleTaskGP(x, y, train_Yvar=torch.full_like(y, 1e-4)).eval()
            with torch.random.fork_rng():
                torch.manual_seed(seed + step)
                if method == "bo":
                    acq = LogExpectedImprovement(model, best_f=y.max())
                else:
                    acq = make_colabo_acquisition(
                        model,
                        bounds,
                        best_f=y.max(),
                        num_samples=num_samples,
                        raw_samples=16,
                        num_restarts=2,
                        location_log_prior=belief if method == "colabo" else None,
                    )
                    ess.append(float(acq.effective_sample_size))
                torch.manual_seed(seed + step + 10000)
                candidate, _ = optimize_acqf(
                    acq,
                    bounds,
                    q=1,
                    num_restarts=2,
                    raw_samples=16,
                    options={"maxiter": 20},
                )
            candidate = candidate.detach()
            observation = _objective(candidate).unsqueeze(-1)
            x = torch.cat((x, candidate))
            y = torch.cat((y, observation))
            cumulative += -observation.item()
            curve.append(float(-y.max()))
        rows.append(
            {
                "method": method,
                "scenario": scenario,
                "seed": seed,
                "rounds": rounds,
                "num_samples": num_samples,
                "initial_points": initial.tolist(),
                "selected_points": x[3:].tolist(),
                "simple_regret": curve[-1],
                "cumulative_regret": cumulative,
                "regret_curve": curve,
                "mean_ess": sum(ess) / len(ess) if ess else None,
                "seconds": perf_counter() - start,
            }
        )
    return rows
