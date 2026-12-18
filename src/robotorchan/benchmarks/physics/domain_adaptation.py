"""Paired target-domain prediction with and without physical residual transfer."""

import math
from time import perf_counter

import torch
from gpytorch.kernels import RBFKernel, ScaleKernel
from torch import Tensor

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.physics.domain_adaptation import physical_domain_kernel
from robotorchan.physics.online_discrepancy import sequential_discrepancy_update

METHODS = ("physical", "target_only", "pooled", "shared_local")
SCENARIOS = ("aligned", "shifted", "opposite")


def run_domain_adaptation_benchmark(
    *,
    method: str,
    scenario: str = "aligned",
    seed: int = 0,
    n_source: int = 16,
    n_target: int = 12,
) -> dict:
    """Score target predictions before each observation, with a common initial target point.

    The physical baseline is fixed and known. GP hyperparameters are fixed
    for all methods; the source-free baseline uses the same marginal
    covariance as shared_local. Opposite residuals stress negative transfer.
    """
    if method not in METHODS or scenario not in SCENARIOS or min(n_source, n_target) < 2:
        raise ValueError("Invalid domain benchmark settings.")
    rng = torch.Generator().manual_seed(seed)
    source = torch.rand(n_source, 1, generator=rng, dtype=torch.double)
    target = torch.rand(n_target + 1, 1, generator=rng, dtype=torch.double)
    noise = 0.1

    def baseline(x: Tensor) -> Tensor:
        return 2 * x[:, 0]

    def residual(x: Tensor) -> Tensor:
        return (2 * math.pi * x).sin()

    source_truth = baseline(source)[:, None] + residual(source)
    correction = residual(target)
    if scenario == "shifted":
        correction = correction + 0.5
    elif scenario == "opposite":
        correction = -correction
    target_truth = baseline(target)[:, None] + correction
    source_y = source_truth + noise * torch.randn(
        source_truth.shape, generator=rng, dtype=source.dtype
    )
    target_y = target_truth + noise * torch.randn(
        target_truth.shape, generator=rng, dtype=target.dtype
    )
    start = perf_counter()
    variance = None
    if method == "physical":
        prediction = baseline(target[1:])[:, None]
    else:

        def kernel():
            base = RBFKernel(active_dims=(0,)).double()
            base.lengthscale = 0.25
            scaled = ScaleKernel(base).double()
            scaled.outputscale = 0.5
            return scaled

        if method == "shared_local":
            source = torch.cat((source, torch.zeros_like(source)), dim=1)
            target = torch.cat((target, torch.ones_like(target)), dim=1)
            covar = physical_domain_kernel(kernel(), [kernel(), kernel()], domain_dim=1)
        else:
            covar = kernel() + kernel()
        X = target[:1]
        Y = target_y[:1] - baseline(X)[:, None]
        if method != "target_only":
            X = torch.cat((source, X))
            Y = torch.cat((source_y - baseline(source)[:, None], Y))
        model = SingleTaskGP(
            X,
            Y,
            train_Yvar=torch.full_like(Y, noise**2),
            covar_module=covar,
            outcome_transform=None,
        )
        result = sequential_discrepancy_update(
            model,
            target[1:],
            target_y[1:],
            baseline,
            observation_variance=torch.full_like(target_y[1:], noise**2),
        )
        prediction, variance = result.mean, result.variance
    elapsed = perf_counter() - start
    error = prediction - target_truth[1:]
    nlpd = None
    coverage = None
    if variance is not None:
        variance = variance.clamp_min(1e-12)
        terms = math.log(2 * math.pi) + variance.log() + error.square() / variance
        nlpd = float(0.5 * terms.mean())
        coverage = float((error.abs() <= 1.96 * variance.sqrt()).double().mean())
    return {
        "method": method,
        "scenario": scenario,
        "seed": seed,
        "n_source": n_source,
        "n_target": n_target,
        "rmse": float(error.square().mean().sqrt()),
        "early_rmse": float(error[:3].square().mean().sqrt()),
        "mae": float(error.abs().mean()),
        "latent_gaussian_nlpd": nlpd,
        "latent_coverage_95": coverage,
        "seconds": elapsed,
    }
