"""Paired external physics moment benchmark on synthetic extrapolation tasks."""

import argparse
import json

import torch
from gpytorch.kernels import RBFKernel, ScaleKernel

from benchmarks.surrogates.physics_discrepancy import scores
from robotorchan.models import create_model
from robotorchan.physics import ExternalPhysicsEnsemble, PhysicalCovarianceKernel, PhysicsMean


def run(seed, n=8, maxiter=20):
    if n < 3 or maxiter < 1:
        raise ValueError("n must be at least 3 and maxiter positive.")
    generator = torch.Generator().manual_seed(seed)
    x = 0.1 + 0.55 * torch.rand(n, 1, generator=generator, dtype=torch.double)
    grid = torch.linspace(0.7, 1.0, 81, dtype=x.dtype).unsqueeze(-1)

    def truth(z):
        return z * (1 - z) + 0.03 * torch.sin(5 * z)

    y = truth(x) + 0.02 * torch.randn(x.shape, generator=generator, dtype=x.dtype)
    rows = []
    for scenario, scale in (("aligned", 1.0), ("biased", 0.5), ("wrong_sign", -1.0)):

        def predict(z, scale=scale):
            law = scale * z * (1 - z)
            return torch.stack((law - 0.1 * z, law, law + 0.1 * z), dim=-3)

        external = ExternalPhysicsEnsemble(predict)
        for method in ("gp", "mean_only", "mean_covariance"):
            mean = None if method == "gp" else PhysicsMean(external.physical_mean)
            kernel = ScaleKernel(RBFKernel())
            if method == "mean_covariance":
                kernel = kernel + PhysicalCovarianceKernel(external.physical_covariance)
            model = create_model(
                "SingleTaskGP",
                train_X=x,
                train_Y=y,
                train_Yvar=torch.full_like(y, 0.02**2),
                mean_module=mean,
                covar_module=kernel,
                outcome_transform=None,
            )
            model.fit(optimizer_kwargs={"options": {"maxiter": maxiter}})
            with torch.no_grad():
                posterior = model.posterior(grid)
                rows.append(
                    {
                        "seed": seed,
                        "scenario": scenario,
                        "method": method,
                        "n": n,
                        "maxiter": maxiter,
                        "noise_std": 0.02,
                        **scores(truth(grid), posterior.mean, posterior.variance),
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--maxiter", type=int, default=20)
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for row in run(seed, args.n, args.maxiter):
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
