"""Compare statsmodels forecasts and sklearn GP on the existing UCI splits.

External dependencies are benchmark-only. State-space SARIMAX uses native
missing-observation handling; sklearn uses observed timestamps only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from air_quality import COLUMNS
from air_quality import load_archive as load_air
from household_power import load_archive as load_power
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from robotorchan.temporal.forecast import ForecastResult
from robotorchan.temporal.forecasting.validation import rolling_forecast_backtest

METHODS = ("sarimax_ar1", "sarimax_daily", "sklearn_matern")


def run(values, start, method):
    y = values[start : start + 216, None]
    times = torch.arange(len(y), dtype=y.dtype) / 24
    origins = list(range(167, len(y) - 6, 6))

    def predict(t, history, future):
        valid = torch.isfinite(history[:, 0])
        if method == "sklearn_matern":
            kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel()
            model = GaussianProcessRegressor(
                kernel=kernel, normalize_y=True, alpha=1e-8, random_state=10
            )
            model.fit(t[valid, None].numpy(), history[valid, 0].numpy())
            mean, sd = model.predict(future[:, None].numpy(), return_std=True)
            variance = sd**2
        else:
            seasonal = (1, 0, 0, 24) if method == "sarimax_daily" else (0, 0, 0, 0)
            model = SARIMAX(
                history[:, 0].numpy(),
                order=(1, 0, 0),
                seasonal_order=seasonal,
                trend="c",
                enforce_stationarity=True,
            )
            fitted = model.fit(disp=False, maxiter=50)
            prediction = fitted.get_forecast(steps=len(future))
            mean = np.asarray(prediction.predicted_mean)
            variance = np.asarray(prediction.var_pred_mean)
        return ForecastResult(
            torch.as_tensor(mean, dtype=y.dtype)[:, None],
            torch.as_tensor(variance, dtype=y.dtype).clamp_min(1e-12)[:, None],
        )

    started = time.perf_counter()
    result = rolling_forecast_backtest(times, y, origins=origins, horizons=6, predictor=predict)
    metrics = result.metrics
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
            row[metric] = float(getattr(metrics, metric)[h, 0]) if count else None
        rows.append(row)
    return {"horizons": rows, "elapsed_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--air", type=Path, required=True)
    parser.add_argument("--power", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, air = load_air(args.air)
    _, power = load_power(args.power)
    series = [
        ("air_quality", column, air[:, j], (0, 24 * 60, 24 * 180))
        for j, column in enumerate(COLUMNS)
    ]
    series.append(("power", "Global_active_power", power, (24 * 30, 24 * 180, 24 * 365)))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "external_forecast.jsonl").open("w") as stream:
        for dataset, column, values, starts in series:
            for start in starts:
                for method in METHODS:
                    row = run(values, start, method)
                    record = dict(row, dataset=dataset, column=column)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
