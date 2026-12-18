"""Paired prequential evaluation of temporal GP update strategies."""

import math
import time
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.adaptive import adaptive_streaming_update
from robotorchan.models.temporal.scalable import make_temporal_svgp
from robotorchan.models.temporal.streaming import StreamingVariationalGP
from robotorchan.models.temporal.weighted import make_temporal_weighted_gp
from robotorchan.temporal.drift import CUSUMState, RetrainingPolicy, predictive_residuals

METHODS = ("full_refit", "window", "weighted", "streaming", "elapsed", "adaptive")
SCENARIOS = ("stationary", "abrupt", "gradual", "irregular")


@dataclass(frozen=True)
class OnlineBenchmarkResult:
    """Per-batch prequential predictions and update costs on CPU."""

    method: str
    scenario: str
    seed: int
    times: Tensor
    outcomes: Tensor
    mean: Tensor
    variance: Tensor
    prediction_seconds: Tensor
    update_seconds: Tensor
    retained_rows: Tensor
    parameter_bytes: Tensor
    actions: tuple[str, ...]

    def summary(self) -> dict:
        """Aggregate predictive scores and measured costs."""
        residual, nlpd = predictive_residuals(self.outcomes, self.mean, self.variance)
        return {
            "method": self.method,
            "scenario": self.scenario,
            "seed": self.seed,
            "rmse": float((self.outcomes - self.mean).square().mean().sqrt()),
            "nlpd": float(nlpd.mean()),
            "coverage_95": float((residual.abs() <= 1.95996398454).double().mean()),
            "prediction_seconds": float(self.prediction_seconds.sum()),
            "update_seconds": float(self.update_seconds.sum()),
            "max_retained_rows": int(self.retained_rows.max()),
            "max_parameter_bytes": int(self.parameter_bytes.max()),
            "refit_count": sum(action.endswith("refit") for action in self.actions),
        }


def online_benchmark_data(
    *, scenario: str, seed: int, n: int = 60, noise_std: float = 0.1
) -> tuple[Tensor, Tensor]:
    """Return a seeded time series with a known simulated change."""
    if scenario not in SCENARIOS or n < 4:
        raise ValueError("Unknown scenario or insufficient observations")
    if not math.isfinite(noise_std) or noise_std <= 0:
        raise ValueError("noise_std must be finite and positive")
    generator = torch.Generator().manual_seed(seed)
    if scenario == "irregular":
        steps = 0.3 + 1.4 * torch.rand(n, generator=generator, dtype=torch.double)
        t = steps.cumsum(0)
        t = (t - t[0]) / (t[-1] - t[0])
    else:
        t = torch.linspace(0, 1, n, dtype=torch.double)
    f = torch.sin(12 * t)
    if scenario in ("abrupt", "irregular"):
        f = f + 1.5 * (t >= 0.5)
    elif scenario == "gradual":
        f = f + 3 * (t - 0.5).clamp_min(0)
    y = f + noise_std * torch.randn(n, generator=generator, dtype=t.dtype)
    return t[:, None], y[:, None]


def run_online_benchmark(
    *,
    method: str,
    scenario: str = "abrupt",
    seed: int = 0,
    n: int = 60,
    initial_size: int = 16,
    batch_size: int = 4,
    window_size: int = 16,
    num_inducing: int = 8,
    epochs: int = 20,
    half_life: float = 0.2,
    noise_std: float = 0.1,
) -> OnlineBenchmarkResult:
    """Predict each next batch before updating; never train on future rows.

    Exact baselines refit from scratch with known physical noise. Streaming
    models learn Gaussian noise during SVGP fitting. Retained rows measure
    the algorithm's required raw history, not the benchmark data generator.
    Parameter bytes count registered parameters and buffers, not process RSS
    or transient allocations. Initialization costs are excluded.
    """
    if method not in METHODS:
        raise ValueError("Unknown online benchmark method")
    if not 2 <= initial_size < n or min(batch_size, window_size, num_inducing, epochs) < 1:
        raise ValueError("Invalid benchmark sizes")
    if window_size < 2 or not math.isfinite(half_life) or half_life <= 0:
        raise ValueError("Invalid window or half-life")
    x, y = online_benchmark_data(scenario=scenario, seed=seed, n=n, noise_std=noise_std)
    var = torch.full_like(y, noise_std**2)

    def refit(X, Y):
        base = make_temporal_svgp(X, Y, num_inducing=min(num_inducing, len(X)))
        base.fit(epochs=epochs)
        return StreamingVariationalGP(base)

    def exact(end):
        start = max(0, end - window_size) if method == "window" else 0
        if method == "weighted":
            model = make_temporal_weighted_gp(
                x[:end], y[:end], var[:end], as_of=float(x[end - 1, 0]), half_life=half_life
            )
        else:
            model = SingleTaskGP(
                x[start:end], y[start:end], train_Yvar=var[start:end], outcome_transform=None
            )
        model.fit()
        return model.eval()

    means, variances, pred_cost, update_cost, rows, memory, actions = [], [], [], [], [], [], []
    policy = RetrainingPolicy(min_interval=1, max_interval=None)
    state, count = CUSUMState(), 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if method in METHODS[:3]:
            model = exact(initial_size)
        else:
            model = refit(x[:initial_size], y[:initial_size])
        for start in range(initial_size, n, batch_size):
            end = min(start + batch_size, n)
            new_x, new_y = x[start:end], y[start:end]
            begin = time.perf_counter()
            with torch.no_grad():
                # Score observations using physical noise for fixed-noise exact models.
                noise = var[start:end] if method in METHODS[:3] else True
                posterior = model.posterior(new_x, observation_noise=noise)
                means.append(posterior.mean.detach().clone())
                variances.append(posterior.variance.detach().clone())
            pred_cost.append(time.perf_counter() - begin)
            begin = time.perf_counter()
            if method in METHODS[:3]:
                model = exact(end)
                action = "window_refit" if method == "window" else "full_refit"
            elif method == "adaptive":
                result = adaptive_streaming_update(
                    model,
                    new_x,
                    new_y,
                    policy=policy,
                    state=state,
                    observations_since_fit=count,
                    history_X=x[:start],
                    history_Y=y[:start],
                    refit=refit,
                    window_size=window_size,
                )
                model, state, count, action = (
                    result.model,
                    result.state,
                    result.observations_since_fit,
                    result.action,
                )
            elif method == "elapsed":
                model.append_elapsed_observations(
                    new_x,
                    new_y,
                    previous_as_of=float(x[start - 1, 0]),
                    as_of=float(x[end - 1, 0]),
                    half_life=half_life,
                )
                action = "forget"
            else:
                model.append_observations(new_x, new_y)
                action = "update"
            update_cost.append(time.perf_counter() - begin)
            actions.append(action)
            if method in METHODS[:3]:
                retained = len(model.raw_train_X)
            elif method == "adaptive":
                retained = end
            else:
                retained = 0
            rows.append(retained)
            memory.append(
                sum(t.numel() * t.element_size() for t in model.parameters())
                + sum(t.numel() * t.element_size() for t in model.buffers())
            )
    return OnlineBenchmarkResult(
        method,
        scenario,
        seed,
        x[initial_size:],
        y[initial_size:],
        torch.cat(means),
        torch.cat(variances),
        torch.tensor(pred_cost, dtype=torch.double),
        torch.tensor(update_cost, dtype=torch.double),
        torch.tensor(rows),
        torch.tensor(memory),
        tuple(actions),
    )
