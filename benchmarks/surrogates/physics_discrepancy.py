"""Paired synthetic gray-box prediction benchmark; JSON Lines on stdout."""

import argparse
import json
import math
from collections.abc import Callable
from functools import partial

import torch
from gpytorch.kernels import RBFKernel, ScaleKernel
from torch import Tensor

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    AffinePhysicalLaw,
    ModulatedResidualKernel,
    PhysicalParameter,
    PhysicsMean,
)


def truth(x: Tensor) -> Tensor:
    u = x[..., 0]
    return (1 + u) * (1 + 0.15 * torch.sin(5 * u))


def baseline(x: Tensor, scenario: str) -> Tensor:
    u = x[..., 0]
    if scenario == "accurate":
        return 1 + u
    if scenario == "biased":
        return 1.3 + 0.65 * u
    if scenario == "wrong_trend":
        return 2 - u
    raise ValueError(f"Unknown scenario: {scenario}")


def _kernel() -> ScaleKernel:
    return ScaleKernel(RBFKernel())


def _model(
    method: str, x: Tensor, y: Tensor, noise: Tensor, physical: Callable[[Tensor], Tensor]
) -> SingleTaskGP:
    mean = None
    kernel = _kernel()
    if method == "additive":
        mean = PhysicsMean(physical)
    elif method == "multiplicative":
        mean = PhysicsMean(physical)
        kernel = ModulatedResidualKernel(_kernel(), physical)
    elif method == "affine":
        law = AffinePhysicalLaw(
            physical,
            scale=PhysicalParameter(1.0, trainable=True, lower=0.0),
            offset=PhysicalParameter(0.0, trainable=True),
        )
        mean = PhysicsMean(law)
    elif method != "gp":
        raise ValueError(f"Unknown method: {method}")
    return SingleTaskGP(
        x, y, train_Yvar=noise, mean_module=mean, covar_module=kernel, outcome_transform=None
    )


def scores(target: Tensor, mean: Tensor, variance: Tensor | None) -> dict[str, float | None]:
    error = target - mean
    result = {"rmse": error.square().mean().sqrt().item(), "mae": error.abs().mean().item()}
    if variance is None:
        return {**result, "latent_nlpd": None, "coverage95": None, "width95": None}
    variance = variance.clamp_min(1e-12)
    std = variance.sqrt()
    nlpd = 0.5 * (math.log(2 * math.pi) + variance.log() + error.square() / variance)
    return {
        **result,
        "latent_nlpd": nlpd.mean().item(),
        "coverage95": (error.abs() <= 1.959964 * std).to(mean.dtype).mean().item(),
        "width95": (2 * 1.959964 * std).mean().item(),
    }


def run(seed: int, n: int, maxiter: int) -> list[dict]:
    if n < 3 or maxiter < 1:
        raise ValueError("n must be at least 3 and maxiter positive.")
    generator = torch.Generator().manual_seed(seed)
    x = (0.1 + 0.6 * torch.rand(n, 1, generator=generator, dtype=torch.double)).sort(dim=0).values
    noise_std = 0.02
    y = truth(x).unsqueeze(-1) + noise_std * torch.randn(n, 1, generator=generator, dtype=x.dtype)
    noise = torch.full_like(y, noise_std**2)
    regions = {
        "interpolation": torch.linspace(x.min().item(), x.max().item(), 80, dtype=x.dtype),
        "extrapolation": torch.linspace(0.71, 1.0, 80, dtype=x.dtype),
    }
    rows = []
    for scenario in ("accurate", "biased", "wrong_trend"):
        physical = partial(baseline, scenario=scenario)

        for method in ("physics", "gp", "additive", "multiplicative", "affine"):
            model = None
            if method != "physics":
                torch.manual_seed(seed)
                model = _model(method, x, y, noise, physical)
                model.fit(optimizer_kwargs={"options": {"maxiter": maxiter}})
            for region, points in regions.items():
                query = points.unsqueeze(-1)
                with torch.no_grad():
                    if model is None:
                        mean, variance = physical(query), None
                    else:
                        posterior = model.posterior(query)
                        mean = posterior.mean.squeeze(-1)
                        variance = posterior.variance.squeeze(-1)
                    rows.append(
                        {
                            "seed": seed,
                            "n": n,
                            "maxiter": maxiter,
                            "noise_std": noise_std,
                            "scenario": scenario,
                            "method": method,
                            "region": region,
                            **scores(truth(query), mean, variance),
                        }
                    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--maxiter", type=int, default=30)
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for row in run(seed, args.n, args.maxiter):
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
