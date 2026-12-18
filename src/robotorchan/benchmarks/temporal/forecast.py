"""Reproducible rolling-origin GP forecasting comparison."""

import math

import torch
from torch import Tensor

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.autoregression import autoregressive_features, autoregressive_rows
from robotorchan.temporal.forecast import ForecastResult, direct_forecast, joint_forecast
from robotorchan.temporal.forecasting.recursive import recursive_forecast
from robotorchan.temporal.forecasting.validation import (
    RollingForecastResult,
    rolling_forecast_backtest,
)
from robotorchan.temporal.kernels import make_temporal_kernel
from robotorchan.temporal.regimes import ChangePointKernel

METHODS = ("persistence", "linear_trend", "direct", "recursive_mean", "recursive_path", "joint")
KERNEL_METHODS = (
    "rbf",
    "matern",
    "rq",
    "periodic",
    "locally_periodic",
    "spectral_mixture",
    "change_point",
    "additive",
)
SCENARIOS = ("stationary", "nonstationary", "irregular", "abrupt")


def forecast_benchmark_data(*, scenario: str, seed: int, n: int) -> tuple[Tensor, Tensor]:
    """Generate a common seeded nonlinear series with optional irregular sampling."""
    if scenario not in SCENARIOS or n < 8:
        raise ValueError("Unknown scenario or insufficient observations")
    rng = torch.Generator().manual_seed(seed)
    if scenario == "irregular":
        times = (0.5 + torch.rand(n, generator=rng, dtype=torch.double)).cumsum(0)
        times = (times - times[0]) / (times[-1] - times[0])
    else:
        times = torch.linspace(0, 1, n, dtype=torch.double)
    values = (12 * times).sin() + 0.25 * (27 * times).cos()
    if scenario == "nonstationary":
        values = values + 2 * (times - 0.5).clamp_min(0)
    if scenario == "abrupt":
        values = values + 1.5 * (times >= 0.5).to(times.dtype)
    values += 0.08 * torch.randn(n, generator=rng, dtype=times.dtype)
    return times, values[:, None]


def run_forecast_benchmark(
    *,
    method: str,
    scenario: str = "stationary",
    seed: int = 0,
    n: int = 36,
    initial_size: int = 20,
    horizons: int = 3,
    stride: int = 4,
    num_samples: int = 64,
    fit_steps: int = 8,
) -> RollingForecastResult:
    """Fit fresh models at paired origins, using only available history.

    Direct and recursive models use observation-step lags (0, 1, 2).
    Joint GP uses physical target timestamps; on irregular series these
    are different representations. All methods predict observations.
    Optional KERNEL_METHODS use the same joint forecast path with explicit
    covariance modules. Change-point initialization uses the history median;
    spectral mixtures are initialized only on training data.
    Persistence uses a deterministic repeated last observation, with
    zero predictive variance. Its Gaussian NLPD is not meaningful.
    """
    if method not in METHODS + KERNEL_METHODS:
        raise ValueError("Unknown forecast method")
    if (
        initial_size < horizons + 5
        or initial_size + horizons > n
        or min(horizons, stride, fit_steps) < 1
        or num_samples < 2
    ):
        raise ValueError("Invalid benchmark settings")
    times, y = forecast_benchmark_data(scenario=scenario, seed=seed, n=n)
    origins = list(range(initial_size - 1, n - horizons, stride))
    lags = (0, 1, 2)

    def fit(X, Y, kernel=None):
        model = SingleTaskGP(X, Y, covar_module=kernel)
        model.fit(optimizer_kwargs={"options": {"maxiter": fit_steps}})
        return model.eval().requires_grad_(False)

    def predict(t, history, future):
        with torch.no_grad():
            if method == "persistence":
                mean = history[-1:].expand(horizons, -1)
                samples = mean.expand(num_samples, -1, -1)
                return ForecastResult(mean, torch.zeros_like(mean), samples)
        if method == "linear_trend":
            design = torch.stack((torch.ones_like(t), t), dim=-1)
            coefficients = torch.linalg.lstsq(design, history).solution
            query = torch.stack((torch.ones_like(future), future), dim=-1)
            mean = query @ coefficients
            variance = (history - design @ coefficients).square().mean().clamp_min(1e-12)
            variance = variance.expand_as(mean)
            samples = mean + variance.sqrt() * torch.randn(
                num_samples, *mean.shape, dtype=mean.dtype, device=mean.device
            )
            return ForecastResult(mean, variance, samples)
        if method == "joint" or method in KERNEL_METHODS:
            kernel = None
            if method == "change_point":
                kernel = ChangePointKernel(
                    make_temporal_kernel("matern"),
                    make_temporal_kernel("matern"),
                    location=float(t.median()),
                )
            elif method == "additive":
                kernel = (
                    make_temporal_kernel("linear")
                    + make_temporal_kernel("periodic")
                    + make_temporal_kernel("matern")
                )
            elif method in KERNEL_METHODS:
                kernel = make_temporal_kernel(method)
                if method == "spectral_mixture":
                    kernel = kernel.to(history)
                    kernel.initialize_from_data(t[:, None], history.squeeze(-1))
            model = fit(t[:, None], history, kernel)
            with torch.no_grad():
                return joint_forecast(
                    model, future[:, None], num_samples=num_samples, observation_noise=True
                )
        direct = method == "direct"
        data = autoregressive_rows(
            t,
            history,
            response_lags=lags,
            horizons=tuple(range(1, horizons + 1)) if direct else (1,),
        )
        model = fit(data.X, data.Y)
        with torch.no_grad():
            if direct:
                features, _ = autoregressive_features(t, history, response_lags=lags)
                result = direct_forecast(
                    model,
                    features[-1:],
                    horizons=horizons,
                    num_samples=num_samples,
                    observation_noise=True,
                )
                return ForecastResult(result.mean[0], result.variance[0], result.samples[:, 0])
            return recursive_forecast(
                model,
                history,
                steps=horizons,
                response_lags=lags,
                num_samples=num_samples if method == "recursive_path" else 0,
            )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return rolling_forecast_backtest(
            times, y, origins=origins, horizons=horizons, predictor=predict
        )


def forecast_benchmark_summary(result: RollingForecastResult, method: str) -> dict:
    """JSON-compatible per-horizon scores; undefined scores are null."""
    metrics = result.metrics

    def rows(tensor):
        if tensor is None:
            return None
        return [[float(v) if math.isfinite(v) else None for v in row] for row in tensor.tolist()]

    return {
        "method": method,
        "origins": result.origins.tolist(),
        "count": metrics.count.tolist(),
        "rmse": rows(metrics.rmse),
        "mae": rows(metrics.mae),
        "gaussian_nlpd": None if method == "persistence" else rows(metrics.gaussian_nlpd),
        "coverage": rows(metrics.coverage),
        "interval_width": rows(metrics.interval_width),
        "crps": rows(metrics.crps),
        "energy_score": None if metrics.energy_score is None else metrics.energy_score.tolist(),
    }
