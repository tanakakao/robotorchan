"""Retrospective sensor-gap reconstruction on observed Beijing PM2.5 values."""

import argparse
import json
import time
from pathlib import Path

import torch
from beijing_air_quality import STARTS, STATIONS, load_archive

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.multivariate_state import MultiOutputStateSpaceMaternGP
from robotorchan.temporal.forecast import joint_forecast

METHODS = ("linear", "independent_gp", "coregionalized_state_space")


def run(values, start, method, gap):
    """Reconstruct deliberately hidden observations using only retained data.

    This is retrospective smoothing, not causal filtering or forecasting.
    Both sides of each gap are available to all methods.
    """
    y = values[start : start + 72].clone()
    x = torch.arange(len(y), dtype=y.dtype)[:, None] / 24
    hidden = torch.zeros_like(y, dtype=torch.bool)
    for j in range(len(STATIONS)):
        offset = 24 + 4 * j
        hidden[offset : offset + gap, j] = True
    score = hidden & torch.isfinite(y)
    train = y.masked_fill(hidden, torch.nan)
    center = torch.nanmean(train, dim=0)
    scale = torch.nanmean((train - center).square(), dim=0).sqrt().clamp_min(1e-6)
    z = (train - center) / scale
    started = time.perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(10)
        if method == "coregionalized_state_space":
            model = MultiOutputStateSpaceMaternGP(x, z)
            model.fit(steps=5)
            model.eval().requires_grad_(False)
            with torch.no_grad():
                forecast = joint_forecast(model, x, observation_noise=True)
                mean, variance = forecast.mean, forecast.variance
        else:
            means, variances = [], []
            for j in range(len(STATIONS)):
                valid = torch.isfinite(z[:, j])
                if method == "linear":
                    known = torch.where(valid)[0]
                    query = torch.arange(len(y))
                    right = torch.searchsorted(known, query).clamp(1, len(known) - 1)
                    a, b = known[right - 1], known[right]
                    w = ((query - a) / (b - a)).clamp(0, 1)
                    mean = z[a, j] + w * (z[b, j] - z[a, j])
                    variance = torch.zeros_like(mean)
                else:
                    model = SingleTaskGP(x[valid], z[valid, j : j + 1])
                    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
                    model.eval().requires_grad_(False)
                    with torch.no_grad():
                        forecast = joint_forecast(model, x, observation_noise=True)
                    mean, variance = forecast.mean[:, 0], forecast.variance[:, 0]
                means.append(mean)
                variances.append(variance)
            mean = torch.stack(means, dim=-1)
            variance = torch.stack(variances, dim=-1)
    mean = mean * scale + center
    variance = variance * scale.square()
    rows = []
    for j, station in enumerate(STATIONS):
        valid = score[:, j]
        error = mean[valid, j] - y[valid, j]
        count = len(error)
        rows.append(
            {
                "station": station,
                "count": count,
                "rmse": float(error.square().mean().sqrt()) if count else None,
                "mae": float(error.abs().mean()) if count else None,
                "coverage": (
                    float((error.abs() <= 1.96 * variance[valid, j].sqrt()).double().mean())
                    if count and method != "linear"
                    else None
                ),
                "hours": torch.where(valid)[0].tolist(),
                "observed": y[valid, j].tolist(),
                "mean": mean[valid, j].tolist(),
                "variance": variance[valid, j].tolist(),
            }
        )
    return {
        "start_hour": start,
        "method": method,
        "gap_hours": gap,
        "elapsed_seconds": time.perf_counter() - started,
        "stations": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "beijing_missing.jsonl").open("w") as stream:
        for start in STARTS:
            for gap in (6, 12):
                for method in METHODS:
                    row = run(values, start, method, gap)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
