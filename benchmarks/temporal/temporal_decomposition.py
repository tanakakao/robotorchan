"""Evaluate latent additive components on chronological synthetic data."""

import argparse
import json
import time

import torch

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.decomposition import additive_component_posterior
from robotorchan.temporal.kernels import make_temporal_kernel


def run(seed, n, initial_size, fit_steps, scenario):
    """Fit only aggregate observations; score known latent components on the holdout."""
    generator = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, n, dtype=torch.double)
    phase = 2 * torch.pi * torch.rand((), generator=generator, dtype=t.dtype)
    trend = 1.5 * t
    seasonal = torch.sin(2 * torch.pi * 4 * t + phase)
    if scenario == "changing_period":
        seasonal = torch.sin(2 * torch.pi * (3 * t + 2 * t.square()) + phase)
    residual = 0.25 * torch.sin(2 * torch.pi * 9 * t + phase)
    truth = torch.stack((trend, seasonal, residual))
    y = truth.sum(0) + 0.08 * torch.randn(n, generator=generator, dtype=t.dtype)
    x = t[:, None]
    rows = []
    for method in ("periodic", "locally_periodic"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            kernel = (
                make_temporal_kernel("linear")
                + make_temporal_kernel(method, period_length=0.3)
                + make_temporal_kernel("matern", lengthscale=0.1)
            )
            started = time.perf_counter()
            model = SingleTaskGP(x[:initial_size], y[:initial_size, None], covar_module=kernel)
            model.fit(optimizer_kwargs={"options": {"maxiter": fit_steps}})
            model.eval()
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            with torch.no_grad():
                posterior = additive_component_posterior(model, x[initial_size:])
                native = model.posterior(x[initial_size:])
                torch.testing.assert_close(posterior.total_mean, native.mean.squeeze(-1))
                target = truth[:, initial_size:]
                error = posterior.mean - target
                # Offsets are not identifiable from the sum; report shape error separately.
                centered = error - error.mean(dim=-1, keepdim=True)
                width = 1.95996398454 * posterior.variance.clamp_min(0).sqrt()
                rmse = error.square().mean(-1).sqrt()
                shape_rmse = centered.square().mean(-1).sqrt()
                coverage = (error.abs() <= width).double().mean(-1)
                total_rmse = (posterior.total_mean - target.sum(0)).square().mean().sqrt()
            rows.append(
                {
                    "seed": seed,
                    "scenario": scenario,
                    "method": method,
                    "n": n,
                    "initial_size": initial_size,
                    "fit_steps": fit_steps,
                    "components": ["trend", "seasonality", "residual"],
                    "component_rmse": rmse.tolist(),
                    "component_shape_rmse": shape_rmse.tolist(),
                    "component_coverage": coverage.tolist(),
                    "latent_total_rmse": float(total_rmse),
                    "fit_seconds": fit_seconds,
                    "prediction_seconds": time.perf_counter() - started,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="10,11,12")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--initial-size", type=int, default=48)
    parser.add_argument("--fit-steps", type=int, default=20)
    args = parser.parse_args()
    if not 8 <= args.initial_size <= args.n - 2 or args.fit_steps < 1:
        parser.error("Require at least eight training and two holdout points")
    for seed in map(int, args.seeds.split(",")):
        for scenario in ("fixed_period", "changing_period"):
            for row in run(seed, args.n, args.initial_size, args.fit_steps, scenario):
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
