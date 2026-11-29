"""Small reproducible CPU benchmark for scalable temporal regression."""

import math
from dataclasses import dataclass
from time import perf_counter

import torch
from gpytorch.kernels import MaternKernel, ScaleKernel

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.scalable import (
    make_temporal_local_gp,
    make_temporal_ski_gp,
    make_temporal_svgp,
)
from robotorchan.models.temporal.state_space import StateSpaceMaternGP


@dataclass(frozen=True)
class TemporalBenchmarkResult:
    method: str
    n_train: int
    n_used: int
    fit_seconds: float
    cold_seconds: float
    warm_seconds: float
    rmse: float
    nlpd: float
    coverage_95: float


def benchmark_temporal_gp(
    *,
    n_train: int = 64,
    n_test: int = 24,
    num_inducing: int = 16,
    grid_size: int = 64,
    local_size: int = 24,
    steps: int = 20,
    repeats: int = 3,
    seed: int = 42,
) -> list[TemporalBenchmarkResult]:
    """Compare noisy future observations under a chronological split.

    CPU float64 only. Timings include model construction in fit time and
    terminal-state preparation in cold prediction time. Optimizer budgets
    are iteration limits, not equivalent computational budgets.
    """
    if min(n_train, n_test, num_inducing, local_size, steps, repeats) < 1:
        raise ValueError("Benchmark sizes and iteration counts must be positive")
    if n_train < 2 or grid_size < 4:
        raise ValueError("Require at least two observations and four grid points")
    generator = torch.Generator().manual_seed(seed)
    x = torch.linspace(0, 1, n_train + n_test, dtype=torch.double).unsqueeze(-1)
    y = (8 * x).sin() + 0.1 * torch.randn(x.shape, generator=generator, dtype=x.dtype)
    train_x, test_x = x[:n_train], x[n_train:]
    train_y, test_y = y[:n_train], y[n_train:]
    results = []
    with torch.random.fork_rng(devices=[]):
        for method in ("exact", "ski", "svgp", "local", "state_space"):
            torch.manual_seed(seed)
            start = perf_counter()
            kernel = ScaleKernel(MaternKernel(nu=1.5)).double()
            if method == "exact":
                model = SingleTaskGP(train_x, train_y, covar_module=kernel)
            elif method == "ski":
                model = make_temporal_ski_gp(
                    train_x,
                    train_y,
                    grid_size=grid_size,
                    grid_bounds=(-0.1, 1.1),
                    base_kernel=MaternKernel(nu=1.5),
                )
            elif method == "svgp":
                model = make_temporal_svgp(
                    train_x,
                    train_y,
                    num_inducing=min(num_inducing, n_train),
                    covar_module=kernel,
                )
            elif method == "local":
                model = make_temporal_local_gp(
                    train_x,
                    train_y,
                    center=float(train_x[-1, 0]),
                    size=local_size,
                    covar_module=kernel,
                )
            else:
                model = StateSpaceMaternGP(train_x, train_y)
            if method == "svgp":
                model.fit(epochs=steps, batch_size=min(32, n_train))
            elif method == "state_space":
                model.fit(steps=steps)
            else:
                model.fit(optimizer_kwargs={"options": {"maxiter": steps}})
            model.eval()
            model.requires_grad_(False)
            fit_seconds = perf_counter() - start
            with torch.no_grad():
                start = perf_counter()
                if method == "state_space":
                    model.prepare_future_prediction()
                posterior = model.posterior(test_x, observation_noise=True)
                mean, variance = posterior.mean, posterior.variance.clamp_min(1e-12)
                cold_seconds = perf_counter() - start
                start = perf_counter()
                for _ in range(repeats):
                    posterior = model.posterior(test_x, observation_noise=True)
                    _ = posterior.mean, posterior.variance
                warm_seconds = (perf_counter() - start) / repeats
                error = test_y - mean
                rmse = error.square().mean().sqrt()
                nlpd = 0.5 * (math.log(2 * math.pi) + variance.log() + error.square() / variance)
                coverage = (error.abs() <= 1.96 * variance.sqrt()).double().mean()
            results.append(
                TemporalBenchmarkResult(
                    method=method,
                    n_train=n_train,
                    n_used=min(local_size, n_train) if method == "local" else n_train,
                    fit_seconds=fit_seconds,
                    cold_seconds=cold_seconds,
                    warm_seconds=warm_seconds,
                    rmse=float(rmse),
                    nlpd=float(nlpd.mean()),
                    coverage_95=float(coverage),
                )
            )
    return results
