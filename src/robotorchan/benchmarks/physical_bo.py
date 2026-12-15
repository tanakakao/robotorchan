"""Paired finite-domain BO pilot with physical and optimality priors."""

from time import perf_counter

import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.means import ZeroMean
from torch import Tensor, nn

from robotorchan.acquisition.colabo import select_colabo_candidates
from robotorchan.acquisition.prior_guided import make_pibo_acquisition
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.physics.discrepancy import PhysicalCovarianceKernel
from robotorchan.physics.means import PhysicsMean

METHODS = ("bo", "physical_mean", "uncertain_physics", "pibo", "colabo")
SCENARIOS = ("aligned", "biased", "opposite")


class LocationBelief(nn.Module):
    def __init__(self, center: float):
        super().__init__()
        self.center = center

    def forward(self, x: Tensor) -> Tensor:
        return -12 * (x[..., 0] - self.center).square()


def run_physical_bo_benchmark(
    *,
    scenario: str,
    seed: int,
    rounds: int = 8,
    num_candidates: int = 41,
    num_samples: int = 128,
    fit_steps: int = 0,
    methods: tuple[str, ...] = METHODS,
) -> list[dict]:
    """Compare equal-budget sequential policies on a common finite domain.

    The noiseless synthetic truth is used only by the evaluator and regret
    calculation. Fixed covariance settings isolate prior effects by default.
    An optional positive fit budget enables marginal likelihood learning.
    The same observation noise is assigned to each evaluation round.
    """
    if (
        scenario not in SCENARIOS
        or rounds < 1
        or num_candidates < rounds + 3
        or num_samples < 1
        or fit_steps < 0
        or not methods
        or len(set(methods)) != len(methods)
        or any(method not in METHODS for method in methods)
    ):
        raise ValueError("Invalid physical BO benchmark settings.")
    rng = torch.Generator().manual_seed(seed)
    pool = torch.linspace(0, 1, num_candidates, dtype=torch.double)[:, None]
    u = pool[:, 0]
    truth = -(u - 0.75).square() + 0.06 * torch.sin(12 * u)
    optimum = truth.max()
    initial = torch.randperm(num_candidates, generator=rng)[:3]
    noise_std = 0.015
    errors = noise_std * torch.randn(3 + rounds, generator=rng, dtype=pool.dtype)
    center = {"aligned": 0.75, "biased": 0.55, "opposite": 0.15}[scenario]

    def physical(z):
        return -(z[..., 0] - center).square()

    def covariance(a, b, *, diag):
        left, right = a[..., 0] - center, b[..., 0] - center
        return 0.25 * (left * right if diag else left.unsqueeze(-1) * right.unsqueeze(-2))

    belief = LocationBelief(center)
    rows = []
    for method in methods:
        indices = initial.clone()
        y = (truth[indices] + errors[:3])[:, None]
        eligible = torch.ones(num_candidates, dtype=torch.bool)
        eligible[indices] = False
        curve = [float(optimum - truth[indices].max())]
        regret = 0.0
        ess = []
        start = perf_counter()
        for step in range(rounds):
            base = RBFKernel().double()
            base.lengthscale = 0.2
            kernel = ScaleKernel(base).double()
            kernel.outputscale = 0.1
            if method == "uncertain_physics":
                kernel = kernel + PhysicalCovarianceKernel(covariance)
            mean = (
                PhysicsMean(physical)
                if method in ("physical_mean", "uncertain_physics")
                else ZeroMean()
            )
            model = SingleTaskGP(
                pool[indices],
                y,
                train_Yvar=torch.full_like(y, noise_std**2),
                covar_module=kernel,
                mean_module=mean,
                outcome_transform=None,
            )
            if fit_steps:
                model.fit(optimizer_kwargs={"options": {"maxiter": fit_steps}})
            model.eval()
            if method == "colabo":
                result = select_colabo_candidates(
                    model,
                    pool,
                    best_f=y.max(),
                    num_samples=num_samples,
                    location_log_prior=belief,
                    eligible=eligible,
                    seed=seed + step,
                )
                index = result.indices[0]
                ess.append(float(result.effective_sample_size))
            else:
                acq = LogExpectedImprovement(model, best_f=y.max())
                if method == "pibo":
                    acq = make_pibo_acquisition(acq, belief, iteration=step + 1, log=True)
                with torch.no_grad():
                    scores = acq(pool[:, None]).masked_fill(~eligible, -torch.inf)
                    index = scores.argmax()
            eligible[index] = False
            indices = torch.cat((indices, index.reshape(1)))
            y = torch.cat((y, (truth[index] + errors[3 + step]).reshape(1, 1)))
            regret += float(optimum - truth[index])
            curve.append(float(optimum - truth[indices].max()))
        rows.append(
            {
                "method": method,
                "scenario": scenario,
                "seed": seed,
                "rounds": rounds,
                "num_candidates": num_candidates,
                "num_samples": num_samples,
                "fit_steps": fit_steps,
                "noise_std": noise_std,
                "initial_indices": initial.tolist(),
                "selected_indices": indices[3:].tolist(),
                "simple_regret": curve[-1],
                "cumulative_regret": regret,
                "regret_curve": curve,
                "mean_ess": sum(ess) / len(ess) if ess else None,
                "seconds": perf_counter() - start,
            }
        )
    return rows
