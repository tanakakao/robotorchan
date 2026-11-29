"""Small reproducible CPU benchmark for scalable temporal regression."""

import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from time import perf_counter

import torch
from gpytorch.kernels import GridInterpolationKernel, MaternKernel, ScaleKernel
from linear_operator.operators import KroneckerProductLinearOperator, ToeplitzLinearOperator

from robotorchan.models.standard.multitask import KroneckerMultiTaskGP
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
    peak_rss_bytes: int | None = None
    posterior_mean_rmse_vs_exact: float | None = None
    posterior_covariance_error_vs_exact: float | None = None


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
    methods: tuple[str, ...] = ("exact", "ski", "svgp", "local", "state_space"),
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
    if not methods or any(
        method not in ("exact", "ski", "svgp", "local", "state_space") for method in methods
    ):
        raise ValueError("Unknown or empty benchmark methods")
    generator = torch.Generator().manual_seed(seed)
    x = torch.linspace(0, 1, n_train + n_test, dtype=torch.double).unsqueeze(-1)
    y = (8 * x).sin() + 0.1 * torch.randn(x.shape, generator=generator, dtype=x.dtype)
    train_x, test_x = x[:n_train], x[n_train:]
    train_y, test_y = y[:n_train], y[n_train:]
    results = []
    reference = None
    with torch.random.fork_rng(devices=[]):
        ordered_methods = sorted(methods, key=lambda method: method != "exact")
        for method in ordered_methods:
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
            mean_error = covariance_error = None
            with torch.no_grad():
                latent = model.posterior(test_x)
                latent_mean = latent.mean
                latent_cov = latent.mvn.covariance_matrix
                if method == "exact":
                    reference = (latent_mean.clone(), latent_cov.clone())
                if reference is not None:
                    ref_mean, ref_cov = reference
                    mean_error = float((latent_mean - ref_mean).square().mean().sqrt())
                    covariance_error = float(
                        (latent_cov - ref_cov).norm() / ref_cov.norm().clamp_min(1e-12)
                    )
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
                    posterior_mean_rmse_vs_exact=mean_error,
                    posterior_covariance_error_vs_exact=covariance_error,
                )
            )
    return sorted(results, key=lambda row: methods.index(row.method))


def benchmark_temporal_gp_isolated(
    *,
    methods: tuple[str, ...] = ("exact", "ski", "svgp", "local", "state_space"),
    **kwargs,
) -> list[TemporalBenchmarkResult]:
    """Measure whole-process peak RSS in a fresh interpreter for each model.

    RSS includes interpreter, libraries, training and prediction allocations.
    Linux and macOS use resource; Windows uses peak working set size.
    Other platforms return None. Startup time is excluded from the model timing metrics.
    """
    results = []
    for method in methods:
        config = json.dumps(dict(kwargs, methods=[method]))
        completed = subprocess.run(
            [sys.executable, "-m", __name__, config],
            check=True,
            capture_output=True,
            text=True,
        )
        results.append(TemporalBenchmarkResult(**json.loads(completed.stdout)))
    return results


def benchmark_temporal_sensitivity(
    *,
    inducing_counts: tuple[int, ...] = (8, 16, 32),
    grid_sizes: tuple[int, ...] = (32, 64, 128),
    local_sizes: tuple[int, ...] = (16, 32, 64),
    **kwargs,
) -> list[dict]:
    """Vary one approximation parameter at a time on the same dataset."""
    results = []
    for method, parameter, values in (
        ("svgp", "num_inducing", inducing_counts),
        ("ski", "grid_size", grid_sizes),
        ("local", "local_size", local_sizes),
    ):
        for value in values:
            config = dict(kwargs, **{parameter: value})
            row = benchmark_temporal_gp(methods=(method,), **config)[0]
            results.append(dict(asdict(row), parameter=parameter, parameter_value=value))
    return results


def benchmark_ski_approximation(
    *,
    n_train: int = 64,
    n_test: int = 24,
    grid_sizes: tuple[int, ...] = (16, 32, 64, 128),
    lengthscale: float = 0.15,
    noise_variance: float = 0.01,
) -> list[dict]:
    """Isolate SKI covariance approximation error with fixed GP parameters.

    Dense conditioning is intentional here: this diagnostic measures accuracy,
    not scalable inference speed. Both models use the same zero mean, unit
    output variance, Matérn 3/2 lengthscale and observation noise.
    """
    if min(n_train, n_test) < 1 or lengthscale <= 0 or noise_variance <= 0:
        raise ValueError("Sizes, lengthscale and noise must be positive")
    if any(size < 4 for size in grid_sizes):
        raise ValueError("Grid sizes must be at least four")
    x = torch.linspace(0, 1, n_train + n_test, dtype=torch.double).unsqueeze(-1)
    y = (8 * x[:n_train]).sin()
    eye = torch.eye(n_train, dtype=x.dtype)

    def condition(covariance):
        cross = covariance[n_train:, :n_train]
        chol = torch.linalg.cholesky(covariance[:n_train, :n_train] + noise_variance * eye)
        mean = cross @ torch.cholesky_solve(y, chol)
        cov = covariance[n_train:, n_train:] - cross @ torch.cholesky_solve(cross.T, chol)
        return mean, cov

    with torch.no_grad():
        kernel = MaternKernel(nu=1.5).double()
        kernel.lengthscale = lengthscale
        exact = kernel(x).to_dense()
        mean, cov = condition(exact)
        results = []
        for size in grid_sizes:
            ski = GridInterpolationKernel(
                kernel, grid_size=size, num_dims=1, grid_bounds=[(-0.1, 1.1)]
            ).double()
            approximate = ski(x).to_dense()
            approx_mean, approx_cov = condition(approximate)
            results.append(
                {
                    "grid_size": size,
                    "kernel_relative_error": float((approximate - exact).norm() / exact.norm()),
                    "posterior_mean_rmse": float((approx_mean - mean).square().mean().sqrt()),
                    "posterior_covariance_relative_error": float(
                        (approx_cov - cov).norm() / cov.norm()
                    ),
                }
            )
    return results


def benchmark_structured_matmul(
    *, time_sizes: tuple[int, ...] = (32, 64, 128), task_size: int = 4, repeats: int = 5
) -> list[dict]:
    """Compare native structured covariance matvecs against dense references.

    Timings exclude construction and dense materialization. This measures
    matrix operations, not end-to-end GP fitting or posterior inference.
    """
    if task_size < 1 or repeats < 1 or any(n < 2 for n in time_sizes):
        raise ValueError("Invalid structured benchmark sizes")
    results = []
    with torch.no_grad():
        for n in time_sizes:
            t = torch.linspace(0, 1, n, dtype=torch.double).unsqueeze(-1)
            s = torch.linspace(0, 1, task_size, dtype=t.dtype).unsqueeze(-1)
            kernel = MaternKernel(nu=1.5).double()
            kt = kernel(t).to_dense()
            ks = kernel(s).to_dense()
            for name, operator, dense in (
                ("toeplitz", ToeplitzLinearOperator(kt[:, 0]), kt),
                ("kronecker", KroneckerProductLinearOperator(kt, ks), torch.kron(kt, ks)),
            ):
                rhs = torch.ones(dense.shape[-1], 1, dtype=t.dtype)
                expected = dense @ rhs
                actual = operator.matmul(rhs)
                start = perf_counter()
                for _ in range(repeats):
                    operator.matmul(rhs)
                structured_seconds = (perf_counter() - start) / repeats
                start = perf_counter()
                for _ in range(repeats):
                    dense @ rhs
                dense_seconds = (perf_counter() - start) / repeats
                results.append(
                    {
                        "method": name,
                        "matrix_size": dense.shape[-1],
                        "structured_seconds": structured_seconds,
                        "dense_seconds": dense_seconds,
                        "relative_error": float((actual - expected).norm() / expected.norm()),
                        "dense_elements": dense.numel(),
                        "factor_elements": n if name == "toeplitz" else n**2 + task_size**2,
                    }
                )
    return results


def benchmark_block_temporal_gp(
    *, n_train: int = 32, n_test: int = 12, n_tasks: int = 3, steps: int = 10, seed: int = 42
) -> list[dict]:
    """Compare correlated block-design GP with independent-output exact GP.

    This is a model comparison, not an isolated Kronecker solver comparison:
    cross-task covariance and likelihood parameterizations differ.
    """
    if n_train < 2 or n_test < 1 or n_tasks < 2 or steps < 1:
        raise ValueError("Invalid block benchmark sizes")
    generator = torch.Generator().manual_seed(seed)
    x = torch.linspace(0, 1, n_train + n_test, dtype=torch.double).unsqueeze(-1)
    phases = torch.linspace(0, 0.5, n_tasks, dtype=x.dtype)
    y = (8 * x + phases).sin()
    y = y + 0.1 * torch.randn(y.shape, generator=generator, dtype=x.dtype)
    results = []
    with torch.random.fork_rng(devices=[]):
        for method in ("independent", "kronecker"):
            torch.manual_seed(seed)
            start = perf_counter()
            if method == "kronecker":
                model = KroneckerMultiTaskGP(x[:n_train], y[:n_train])
            else:
                model = SingleTaskGP(x[:n_train], y[:n_train])
            model.fit(optimizer_kwargs={"options": {"maxiter": steps}})
            model.eval()
            model.requires_grad_(False)
            fit_seconds = perf_counter() - start
            with torch.no_grad():
                start = perf_counter()
                posterior = model.posterior(x[n_train:])
                mean, variance = posterior.mean, posterior.variance
                prediction_seconds = perf_counter() - start
                rmse = (mean - y[n_train:]).square().mean().sqrt()
            results.append(
                {
                    "method": method,
                    "n_train": n_train,
                    "n_tasks": n_tasks,
                    "fit_seconds": fit_seconds,
                    "prediction_seconds": prediction_seconds,
                    "rmse": float(rmse),
                    "mean_latent_variance": float(variance.mean()),
                }
            )
    return results


def _peak_rss_bytes() -> int | None:
    if sys.platform in ("linux", "darwin"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss * (1024 if sys.platform == "linux" else 1))
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                *(
                    (name, ctypes.c_size_t)
                    for name in (
                        "PeakWorkingSetSize",
                        "WorkingSetSize",
                        "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage",
                        "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage",
                        "PagefileUsage",
                        "PeakPagefileUsage",
                    )
                ),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        get_memory = psapi.GetProcessMemoryInfo
        get_memory.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        get_memory.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)
    return None


def _main() -> None:
    config = json.loads(sys.argv[1])
    row = asdict(benchmark_temporal_gp(**config)[0])
    row["peak_rss_bytes"] = _peak_rss_bytes()
    print(json.dumps(row))


if __name__ == "__main__":
    _main()
