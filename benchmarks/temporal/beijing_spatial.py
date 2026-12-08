"""Geographic GP forecasting and held-station transfer on Beijing air quality."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from beijing_air_quality import STARTS, STATIONS, load_archive

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.spatiotemporal import make_spatiotemporal_kernel

# Longitude/latitude from the station table for the same UCI dataset.
COORDINATE_SOURCE = "https://doi.org/10.3390/su14095104"
COORDINATES = ((116.397, 39.982), (116.230, 40.217), (116.417, 39.929))
METHODS = ("pooled_time", "joint", "product", "sum", "sum_product")


def run(values, start, method, held_station):
    """Use a common chronological split, optionally hiding an entire station."""
    y = values[start : start + 84]
    t = torch.arange(len(y), dtype=y.dtype) / 24
    coords = y.new_tensor(COORDINATES)
    # Local tangent-plane approximation; both spatial axes use the same scale.
    xy = (coords - coords.mean(0)) * y.new_tensor([111.2 * math.cos(math.radians(40)), 111.2]) / 30
    x = torch.cat(
        (
            t[:, None, None].expand(-1, len(STATIONS), 1),
            xy[None].expand(len(t), -1, -1),
        ),
        dim=-1,
    )
    train = torch.isfinite(y[:72])
    test = torch.isfinite(y[72:])
    if held_station is not None:
        train[:, held_station] = False
        test[:, [j for j in range(len(STATIONS)) if j != held_station]] = False
    train_x, train_y = x[:72][train], y[:72][train][:, None]
    test_x = x[72:][test]
    observed = y[72:][test]
    if method == "pooled_time":
        train_x, test_x = train_x[:, :1], test_x[:, :1]
        kernel = None
    elif method == "joint":
        kernel = None
    else:
        kernel = make_spatiotemporal_kernel(time_dim=0, spatial_dims=(1, 2), composition=method)
    started = time.perf_counter()
    model = SingleTaskGP(train_x, train_y, covar_module=kernel)
    model.fit(optimizer_kwargs={"options": {"maxiter": 8}})
    model.eval()
    with torch.no_grad():
        posterior = model.posterior(test_x, observation_noise=True)
        mean = posterior.mean.flatten()
        variance = posterior.variance.flatten().clamp_min(1e-12)
    error = mean - observed
    nlpd = 0.5 * (torch.log(2 * torch.pi * variance) + error.square() / variance)
    hours, stations = torch.where(test)
    return {
        "start_hour": start,
        "method": method,
        "held_station": None if held_station is None else STATIONS[held_station],
        "n_train": int(train.sum()),
        "count": len(error),
        "rmse": float(error.square().mean().sqrt()),
        "mae": float(error.abs().mean()),
        "nlpd": float(nlpd.mean()),
        "coverage": float((error.abs() <= 1.96 * variance.sqrt()).double().mean()),
        "elapsed_seconds": time.perf_counter() - started,
        "hours": (hours + 72).tolist(),
        "stations": [STATIONS[j] for j in stations.tolist()],
        "observed": observed.tolist(),
        "mean": mean.tolist(),
        "variance": variance.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "coordinate_source": COORDINATE_SOURCE,
        "longitude_latitude": dict(zip(STATIONS, COORDINATES, strict=True)),
        "spatial_scale_km": 30,
        "temporal_scale_hours": 24,
        "starts": STARTS,
        "methods": METHODS,
        "initial_hours": 72,
        "horizon_hours": 12,
        "fit_steps": 8,
    }
    (args.output / "beijing_spatial_manifest.json").write_text(json.dumps(manifest, indent=2))
    with (args.output / "beijing_spatial.jsonl").open("w") as stream:
        for start in STARTS:
            for held in (None, 0, 1, 2):
                for method in METHODS:
                    torch.manual_seed(10)
                    row = run(values, start, method, held)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
