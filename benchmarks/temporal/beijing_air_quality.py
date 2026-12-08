"""Forecast PM2.5 at multiple Beijing stations with chronological holdouts.

UCI Beijing Multi-Site Air-Quality Data (501), CC BY 4.0.
Stations are output channels, not numerical spatial coordinates. A separate
geographic kernel benchmark requires verified station coordinates.
"""

import argparse
import csv
import hashlib
import io
import json
import time
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import torch

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.multivariate_state import MultiOutputStateSpaceMaternGP
from robotorchan.temporal.forecast import joint_forecast

STATIONS = ("Aotizhongxin", "Changping", "Dongsi")
METHODS = ("persistence", "independent", "coregionalized")
STARTS = (24 * 30, 24 * 180, 24 * 365)


def load_archive(path):
    """Align station observations on their original hourly timestamps."""
    series = []
    first = datetime(2013, 3, 1)
    with ZipFile(path) as outer:
        nested = [name for name in outer.namelist() if name.endswith(".zip")]
        raw = outer.read(nested[0]) if nested else path.read_bytes()
    with ZipFile(io.BytesIO(raw)) as archive:
        for station in STATIONS:
            names = [
                name
                for name in archive.namelist()
                if name.endswith(".csv") and f"_{station}_" in name
            ]
            if len(names) != 1:
                raise ValueError(f"Expected one station file for {station}")
            with archive.open(names[0]) as stream:
                reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
                records = {}
                for row in reader:
                    stamp = datetime(*(int(row[k]) for k in ("year", "month", "day", "hour")))
                    hour = int((stamp - first).total_seconds() // 3600)
                    if hour < 0 or hour in records:
                        raise ValueError("Invalid station timestamp")
                    value = row["PM2.5"]
                    records[hour] = float("nan") if value in ("NA", "") else float(value)
                series.append(records)
    n = max(max(records) for records in series) + 1
    y = torch.full((n, len(STATIONS)), torch.nan, dtype=torch.double)
    for j, records in enumerate(series):
        indices = list(records)
        y[indices, j] = torch.tensor(list(records.values()), dtype=y.dtype)
    return y


def run(values, start, method, missing):
    """Hold out 12 future hours after 72 hours of aligned station data."""
    y = values[start : start + 84].clone()
    x = torch.arange(len(y), dtype=y.dtype)[:, None] / 24
    train = y[:72].clone()
    if missing == "asynchronous":
        for j in range(len(STATIONS)):
            train[j::3, j] = torch.nan
    center = torch.nanmean(train, dim=0)
    scale = torch.nanmean((train - center).square(), dim=0).sqrt().clamp_min(1e-6)
    z = (train - center) / scale
    started = time.perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(10)
        if method == "coregionalized":
            model = MultiOutputStateSpaceMaternGP(x[:72], z)
            model.fit(steps=5)
            model.eval().requires_grad_(False)
            with torch.no_grad():
                forecast = joint_forecast(model, x[72:], observation_noise=True)
                mean, variance = forecast.mean, forecast.variance
        else:
            means, variances = [], []
            for j in range(len(STATIONS)):
                valid = torch.isfinite(z[:, j])
                if method == "persistence":
                    mean = z[valid, j][-1].expand(12)
                    variance = torch.zeros_like(mean)
                else:
                    model = SingleTaskGP(x[:72][valid], z[valid, j : j + 1])
                    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
                    model.eval().requires_grad_(False)
                    with torch.no_grad():
                        forecast = joint_forecast(model, x[72:], observation_noise=True)
                    mean, variance = forecast.mean[:, 0], forecast.variance[:, 0]
                means.append(mean)
                variances.append(variance)
            mean = torch.stack(means, dim=-1)
            variance = torch.stack(variances, dim=-1)
    mean = mean * scale + center
    variance = variance * scale.square()
    rows = []
    for j, station in enumerate(STATIONS):
        valid = torch.isfinite(y[72:, j])
        error = mean[valid, j] - y[72:, j][valid]
        count = len(error)
        rows.append(
            {
                "station": station,
                "count": count,
                "train_count": int(torch.isfinite(train[:, j]).sum()),
                "rmse": float(error.square().mean().sqrt()) if count else None,
                "mae": float(error.abs().mean()) if count else None,
                "coverage": (
                    float((error.abs() <= 1.96 * variance[valid, j].sqrt()).double().mean())
                    if count and method != "persistence"
                    else None
                ),
            }
        )
    return {
        "start_hour": start,
        "method": method,
        "missing": missing,
        "elapsed_seconds": time.perf_counter() - started,
        "stations": rows,
        "observed": [[float(v) if torch.isfinite(v) else None for v in r] for r in y[72:]],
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
        "source": "https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data",
        "license": "CC BY 4.0",
        "sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "stations": STATIONS,
        "column": "PM2.5",
        "starts": STARTS,
        "methods": METHODS,
        "initial_hours": 72,
        "horizon_hours": 12,
        "fit_steps": 5,
    }
    (args.output / "beijing_manifest.json").write_text(json.dumps(manifest, indent=2))
    with (args.output / "beijing.jsonl").open("w") as stream:
        for start in STARTS:
            for missing in ("native", "asynchronous"):
                for method in METHODS:
                    row = run(values, start, method, missing)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
