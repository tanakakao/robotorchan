"""Compare optimizers against the same fitted, deterministic acquisition."""

import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from botorch.acquisition import AcquisitionFunction
from botorch.acquisition.analytic import PosteriorMean
from botorch.acquisition.monte_carlo import qSimpleRegret
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.optim import OriginalSpaceStrategy, RandomSearchStrategy, SobolSearchStrategy


class CountedAcquisition(AcquisitionFunction):
    """Count evaluated q-batches, including vectorized and gradient evaluations."""

    def __init__(self, acquisition):
        super().__init__(model=acquisition.model)
        self.acquisition = acquisition
        self.evaluations = 0
        self.point_evaluations = 0

    @property
    def X_pending(self):
        return getattr(self.acquisition, "X_pending", None)

    def set_X_pending(self, X_pending=None):
        self.acquisition.set_X_pending(X_pending)

    def forward(self, x):
        points = x.numel() // x.shape[-1]
        self.evaluations += points // x.shape[-2]
        self.point_evaluations += points
        return self.acquisition(x)


def run(seed, dimension, q, n_train):
    # Resolve the shared fixture only when running the fixed-acquisition benchmark.
    fixture_root = str(Path(__file__).resolve().parents[2])
    if fixture_root not in sys.path:
        sys.path.insert(0, fixture_root)
    from high_dimensional.high_dimensional_acqf_optimization import make_problem

    torch.manual_seed(seed)
    model, bounds, _ = make_problem(dimension, n_train=n_train, seed=seed)
    acquisition = (
        PosteriorMean(model)
        if q == 1
        else qSimpleRegret(model, sampler=SobolQMCNormalSampler(torch.Size([64]), seed=seed))
    )
    restarts = 5
    initial_conditions = (
        torch.quasirandom.SobolEngine(dimension * q, scramble=True, seed=seed)
        .draw(restarts, dtype=bounds.dtype)
        .reshape(restarts, q, dimension)
    )
    options = {
        "num_restarts": restarts,
        "raw_samples": None,
        "batch_initial_conditions": initial_conditions,
        "options": {"maxiter": 40},
    }
    original = OriginalSpaceStrategy(bounds, **options)
    strategies = {
        "robotorchan_random": RandomSearchStrategy(bounds, num_samples=256, seed=seed),
        "robotorchan_sobol": SobolSearchStrategy(bounds, num_samples=256, seed=seed),
    }
    for method in ("botorch", "robotorchan_original", *strategies):
        base = {
            "suite": "optimizer",
            "task": "posterior_mean" if q == 1 else "q_simple_regret",
            "method": method,
            "seed": seed,
            "n_train": n_train,
            "dimension": dimension,
            "q": q,
        }
        counted = CountedAcquisition(deepcopy(acquisition))
        # Warm each fresh model's posterior cache before the timed search.
        with torch.no_grad():
            counted(initial_conditions[:1])
        counted.evaluations = 0
        try:
            start = perf_counter()
            if method == "botorch":
                candidate, _ = optimize_acqf(counted, bounds=bounds, q=q, **options)
            elif method == "robotorchan_original":
                candidate = original.optimize(counted, q=q).candidates
            else:
                candidate = strategies[method].optimize(counted, q=q).candidates
            elapsed = perf_counter() - start
            evaluations = counted.evaluations
            with torch.no_grad():
                value = counted(candidate.unsqueeze(0)).item()
            tolerance = 1e-8
            feasible = (
                candidate.shape == (q, dimension)
                and torch.isfinite(candidate).all().item()
                and ((candidate >= bounds[0] - tolerance) & (candidate <= bounds[1] + tolerance))
                .all()
                .item()
            )
            if not feasible or not torch.isfinite(torch.tensor(value, dtype=torch.double)):
                raise ValueError("Invalid acquisition value or candidate outside the box.")
            yield {
                **base,
                "status": "ok",
                "acquisition_value": value,
                "evaluations": evaluations,
                "optimization_seconds": elapsed,
                "candidate": candidate.tolist(),
            }
        except (ValueError, RuntimeError, FloatingPointError) as error:
            yield {
                **base,
                "status": "optimizer_error",
                "evaluations": counted.evaluations,
                "error": str(error),
            }
