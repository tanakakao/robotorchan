"""Compare fitted temporal GP structures on common chronological holdouts."""

import argparse
import json
import time

import torch

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.multivariate_state import MultiOutputStateSpaceMaternGP
from robotorchan.models.temporal.state_space import StateSpaceMaternGP
from robotorchan.temporal.forecast import ForecastResult, joint_forecast
from robotorchan.temporal.forecasting.metrics import evaluate_forecast
from robotorchan.temporal.kernels import make_temporal_kernel
from robotorchan.temporal.spatiotemporal import make_spatiotemporal_kernel

METHODS = {
    "scalar": ("dense_matern", "state_space"),
    "multioutput": ("independent", "state_space_multioutput"),
    "spatiotemporal": ("joint", "product", "sum", "sum_product"),
}


def run(task, method, seed, n, initial_size, fit_steps, num_samples):
    """Use common observations, holdout coordinates and scoring across methods."""
    rng = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, n, dtype=torch.double)
    x = t[:, None]
    locations = t.new_tensor([0.0, 0.5, 1.0])
    if task == "scalar":
        truth = torch.sin(8 * t[:, None])
    elif task == "multioutput":
        truth = torch.stack((torch.sin(8 * t), 0.8 * torch.sin(8 * t) + 0.2 * t), -1)
    else:
        truth = torch.sin(8 * t[:, None]) + torch.cos(3 * locations)
        truth = truth + 0.5 * torch.sin(8 * t[:, None] + 3 * locations)
    y = truth + 0.08 * torch.randn(truth.shape, generator=rng, dtype=t.dtype)
    train_x, future_x = x[:initial_size], x[initial_size:]
    train_y = y[:initial_size]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        started = time.perf_counter()
        if task == "spatiotemporal":
            train_x = torch.cartesian_prod(t[:initial_size], locations)
            future_x = torch.cartesian_prod(t[initial_size:], locations)
            kernel = (
                None
                if method == "joint"
                else make_spatiotemporal_kernel(time_dim=0, spatial_dims=(1,), composition=method)
            )
            model = SingleTaskGP(train_x, train_y.reshape(-1, 1), covar_module=kernel)
        elif method == "state_space":
            model = StateSpaceMaternGP(train_x, train_y, nu=1.5)
        elif method == "state_space_multioutput":
            model = MultiOutputStateSpaceMaternGP(train_x, train_y)
        else:
            kernel = make_temporal_kernel("matern", nu=1.5) if task == "scalar" else None
            model = SingleTaskGP(train_x, train_y, covar_module=kernel)
        if method in ("state_space", "state_space_multioutput"):
            model.fit(steps=fit_steps)
        else:
            model.fit(optimizer_kwargs={"options": {"maxiter": fit_steps}})
        model.eval().requires_grad_(False)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        with torch.no_grad():
            result = joint_forecast(
                model, future_x, observation_noise=True, num_samples=num_samples
            )
            shape = y[initial_size:].shape
            forecast = ForecastResult(
                result.mean.reshape(1, *shape),
                result.variance.reshape(1, *shape),
                result.samples.reshape(num_samples, 1, *shape),
            )
            metrics = evaluate_forecast(forecast, y[initial_size:].unsqueeze(0))
        prediction_seconds = time.perf_counter() - started
    return {
        "task": task,
        "method": method,
        "seed": seed,
        "n": n,
        "initial_size": initial_size,
        "fit_steps": fit_steps,
        "num_samples": num_samples,
        "rmse": float(metrics.rmse.square().mean().sqrt()),
        "mae": float(metrics.mae.mean()),
        "gaussian_nlpd": float(metrics.gaussian_nlpd.mean()),
        "coverage": float(metrics.coverage.mean()),
        "crps": float(metrics.crps.mean()),
        "energy_score": float(metrics.energy_score.mean()),
        "fit_seconds": fit_seconds,
        "prediction_seconds": prediction_seconds,
        "channel_rmse": metrics.rmse.square().mean(0).sqrt().tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="10,11,12")
    parser.add_argument("--n", type=int, default=28)
    parser.add_argument("--initial-size", type=int, default=20)
    parser.add_argument("--fit-steps", type=int, default=8)
    parser.add_argument("--num-samples", type=int, default=64)
    args = parser.parse_args()
    if not 8 <= args.initial_size <= args.n - 2:
        parser.error("Require at least eight training and two holdout time points")
    if args.fit_steps < 1 or args.num_samples < 2:
        parser.error("Require positive fit steps and at least two samples")
    for seed in map(int, args.seeds.split(",")):
        for task, methods in METHODS.items():
            for method in methods:
                row = run(
                    task,
                    method,
                    seed,
                    args.n,
                    args.initial_size,
                    args.fit_steps,
                    args.num_samples,
                )
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
