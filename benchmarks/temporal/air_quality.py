"""Chronological UCI Air Quality forecasting pilot.

Source: Saverio Vito (2008), Air Quality, DOI 10.24432/C59K5F, CC BY 4.0.
Original missing sentinel -200 is converted to NaN. No future imputation.
"""

import argparse
import csv
import hashlib
import io
import json
import time
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import torch

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.state_space import StateSpaceMaternGP
from robotorchan.temporal.forecast import ForecastResult, joint_forecast
from robotorchan.temporal.forecasting.validation import rolling_forecast_backtest
from robotorchan.temporal.kernels import make_temporal_kernel

METHODS = ("persistence", "seasonal_naive", "ar1", "matern", "locally_periodic", "state_space")
COLUMNS = ("CO(GT)", "T", "RH")


def load_archive(path):
    """Preserve hourly slots and reject ambiguous or nonmonotonic timestamps."""
    with ZipFile(path) as archive:
        data = archive.read("AirQualityUCI.csv").decode("utf-8-sig")
    rows = []
    for row in csv.DictReader(io.StringIO(data), delimiter=";"):
        if not row["Date"] or not row["Time"]:
            continue
        stamp = datetime.strptime(row["Date"] + " " + row["Time"], "%d/%m/%Y %H.%M.%S")
        values = []
        for column in COLUMNS:
            text = row[column]
            value = float(text.replace(",", ".")) if text else float("nan")
            values.append(float("nan") if value == -200 else value)
        rows.append((stamp, values))
    first = rows[0][0]
    hours = [int((stamp - first).total_seconds() / 3600) for stamp, _ in rows]
    if any(b <= a for a, b in pairwise(hours)):
        raise ValueError("Expected unique increasing hourly timestamps")
    y = torch.full((hours[-1] + 1, len(COLUMNS)), torch.nan, dtype=torch.double)
    y[hours] = torch.tensor([values for _, values in rows], dtype=y.dtype)
    return first.isoformat(), y


def run(values, start, method):
    """Use 168 historical hours and a common six-hour forecast horizon."""
    y = values[start : start + 216, None]
    times = torch.arange(len(y), dtype=y.dtype) / 24
    origins = list(range(167, len(y) - 6, 6))

    def predict(t, history, future):
        valid = torch.isfinite(history[:, 0])
        x, observed = t[valid, None], history[valid]
        if method in ("persistence", "seasonal_naive", "ar1"):
            last = observed[-1, 0]
            mean = last.expand(len(future)).clone()
            if method == "seasonal_naive":
                for i in range(len(future)):
                    index = len(history) + i - 24
                    if torch.isfinite(history[index, 0]):
                        mean[i] = history[index, 0]
            elif method == "ar1":
                paired = valid[1:] & valid[:-1]
                a = history[:-1, 0][paired]
                b = history[1:, 0][paired]
                if len(a) >= 2:
                    center = observed.mean()
                    phi = ((a - center) * (b - center)).sum()
                    phi = (phi / (a - center).square().sum().clamp_min(1e-12)).clamp(-0.99, 0.99)
                    mean = center + (last - center) * phi ** torch.arange(
                        1, len(future) + 1, dtype=y.dtype
                    )
            # Deterministic baselines are scored only on point accuracy.
            return ForecastResult(mean[:, None], torch.zeros_like(mean[:, None]))
        if method == "state_space":
            model = StateSpaceMaternGP(x, observed, nu=1.5)
            model.fit(steps=5)
        else:
            kind = "locally_periodic" if method == "locally_periodic" else "matern"
            kernel = make_temporal_kernel(
                kind, period_length=1.0 if kind == "locally_periodic" else None
            )
            model = SingleTaskGP(x, observed, covar_module=kernel)
            model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
        model.eval().requires_grad_(False)
        with torch.no_grad():
            return joint_forecast(model, future[:, None], observation_noise=True)

    started = time.perf_counter()
    result = rolling_forecast_backtest(times, y, origins=origins, horizons=6, predictor=predict)
    metrics = result.metrics
    probabilistic = method not in ("persistence", "seasonal_naive", "ar1")
    rows = []
    for h in range(6):
        count = int(metrics.count[h, 0])
        row = {
            "method": method,
            "start_hour": start,
            "horizon_hours": h + 1,
            "count": count,
            "origins": len(origins),
        }
        for metric in ("rmse", "mae", "gaussian_nlpd", "coverage", "crps"):
            row[metric] = (
                float(getattr(metrics, metric)[h, 0])
                if count and (probabilistic or metric in ("rmse", "mae"))
                else None
            )
        rows.append(row)
    return {"horizons": rows, "elapsed_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first, y = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    starts = (0, 24 * 60, 24 * 180)
    manifest = {
        "source": "https://archive.ics.uci.edu/dataset/360/air+quality",
        "doi": "10.24432/C59K5F",
        "license": "CC BY 4.0",
        "creator": "Saverio Vito",
        "sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "first_timestamp": first,
        "columns": COLUMNS,
        "starts": starts,
        "methods": METHODS,
        "initial_hours": 168,
        "window_hours": 216,
        "stride_hours": 6,
        "horizons": 6,
        "fit_steps": 5,
    }
    (args.output / "air_quality_manifest.json").write_text(json.dumps(manifest, indent=2))
    with (args.output / "air_quality.jsonl").open("w") as stream:
        for start in starts:
            for j, column in enumerate(COLUMNS):
                if not torch.isfinite(y[start : start + 168, j]).any():
                    raise ValueError("Empty initial history")
                for method in METHODS:
                    row = run(y[:, j], start, method)
                    stream.write(json.dumps(dict(row, column=column), allow_nan=False) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
