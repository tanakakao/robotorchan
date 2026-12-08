"""Real power forecasting with scalable models and prequential updates."""

import argparse
import json
import time
from pathlib import Path

import torch
from gpytorch.kernels import MaternKernel, ScaleKernel
from household_power import load_archive

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.scalable import (
    make_temporal_local_gp,
    make_temporal_ski_gp,
    make_temporal_svgp,
)
from robotorchan.models.temporal.state_space import StateSpaceMaternGP
from robotorchan.models.temporal.streaming import StreamingVariationalGP

SIZES = (128, 512, 1024)
STARTS = (24 * 30, 24 * 365)
SCALABLE = ("exact", "ski", "svgp", "local", "state_space")
ONLINE = ("full_refit", "window", "streaming", "elapsed")


def fit_model(method, x, y):
    kernel = ScaleKernel(MaternKernel(nu=1.5)).double()
    if method == "ski":
        model = make_temporal_ski_gp(
            x, y, grid_size=128, grid_bounds=(-0.1, 1.5), base_kernel=MaternKernel(nu=1.5)
        )
    elif method == "svgp":
        model = make_temporal_svgp(x, y, num_inducing=min(32, len(x)), covar_module=kernel)
    elif method == "local":
        model = make_temporal_local_gp(
            x, y, center=float(x[-1, 0]), size=64, covar_module=kernel
        )
    elif method == "state_space":
        model = StateSpaceMaternGP(x, y)
    else:
        model = SingleTaskGP(x, y, covar_module=kernel)
    if method == "svgp":
        model.fit(epochs=5, batch_size=min(32, len(x)))
    elif method == "state_space":
        model.fit(steps=5)
    else:
        model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    return model.eval()


def score(y, mean, variance):
    valid = torch.isfinite(y)
    error = y[valid] - mean[valid]
    var = variance[valid].clamp_min(1e-12)
    if not len(error):
        raise ValueError("Empty evaluation interval")
    return {
        "count": len(error),
        "rmse": float(error.square().mean().sqrt()),
        "mae": float(error.abs().mean()),
        "nlpd": float((0.5 * (torch.log(2 * torch.pi * var) + error.square() / var)).mean()),
        "coverage": float((error.abs() <= 1.96 * var.sqrt()).double().mean()),
    }


def predict(model, x):
    with torch.no_grad():
        p = model.posterior(x, observation_noise=True)
        return p.mean.detach(), p.variance.detach()


def scaling(power, start, n, method):
    y = power[start : start + n + 24, None]
    x = torch.arange(len(y), dtype=y.dtype)[:, None] / n
    valid = torch.isfinite(y[:n, 0])
    started = time.perf_counter()
    model = fit_model(method, x[:n][valid], y[:n][valid])
    model.requires_grad_(False)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    if method == "state_space":
        model.prepare_future_prediction()
    mean, variance = predict(model, x[n:])
    cold_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(3):
        predict(model, x[n:])
    return {
        "task": "scaling",
        "method": method,
        "start_hour": start,
        "n_train": n,
        "n_observed": int(valid.sum()),
        "fit_seconds": fit_seconds,
        "cold_seconds": cold_seconds,
        "warm_seconds": (time.perf_counter() - started) / 3,
        **score(y[n:], mean, variance),
    }


def online(power, start, method):
    y = power[start : start + 144, None]
    x = torch.arange(len(y), dtype=y.dtype)[:, None] / 144

    def refit(end):
        begin = max(0, end - 48) if method == "window" else 0
        valid = torch.isfinite(y[begin:end, 0])
        kind = "svgp" if method in ("streaming", "elapsed") else "exact"
        base = fit_model(kind, x[begin:end][valid], y[begin:end][valid])
        return StreamingVariationalGP(base) if kind == "svgp" else base

    started = time.perf_counter()
    model = refit(72)
    initial_seconds = time.perf_counter() - started
    rows = []
    for begin in range(72, 144, 12):
        end = begin + 12
        started = time.perf_counter()
        mean, variance = predict(model, x[begin:end])
        prediction_seconds = time.perf_counter() - started
        valid = torch.isfinite(y[begin:end, 0])
        started = time.perf_counter()
        if method in ("full_refit", "window"):
            model = refit(end)
        elif valid.any():
            new_x, new_y = x[begin:end][valid], y[begin:end][valid]
            if method == "elapsed":
                model.append_elapsed_observations(
                    new_x,
                    new_y,
                    previous_as_of=float(x[begin - 1, 0]),
                    as_of=float(x[end - 1, 0]),
                    half_life=0.25,
                )
            else:
                model.append_observations(new_x, new_y)
        update_seconds = time.perf_counter() - started
        rows.append(
            {
                "hour": begin,
                "prediction_seconds": prediction_seconds,
                "update_seconds": update_seconds,
                "observed": [
                    float(v) if torch.isfinite(v) else None for v in y[begin:end, 0]
                ],
                "mean": mean[:, 0].tolist(),
                "variance": variance[:, 0].tolist(),
            }
        )
    mean = y.new_tensor([v for row in rows for v in row["mean"]])[:, None]
    variance = y.new_tensor([v for row in rows for v in row["variance"]])[:, None]
    return {
        "task": "online",
        "method": method,
        "start_hour": start,
        "initial_seconds": initial_seconds,
        "prediction_seconds": sum(r["prediction_seconds"] for r in rows),
        "update_seconds": sum(r["update_seconds"] for r in rows),
        "batches": rows,
        **score(y[72:], mean, variance),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, power = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "power_adaptation.jsonl").open("w") as stream:
        for start in STARTS:
            for n in SIZES:
                for method in SCALABLE:
                    torch.manual_seed(10)
                    row = scaling(power, start, n, method)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
            for method in ONLINE:
                torch.manual_seed(10)
                row = online(power, start, method)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()


if __name__ == "__main__":
    main()
