"""Compare native and exact Kronecker posterior modes in isolated CPU processes."""

import argparse
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.benchmarks.profiling import _peak_rss_bytes
from robotorchan.models.standard.multitask import KroneckerMultiTaskGP


def measure(mode: str, n_train: int, n_tasks: int) -> dict:
    torch.set_num_threads(1)
    seed = 17
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_x = torch.rand(n_train, 2, dtype=torch.double, generator=generator)
    phases = torch.linspace(0, 0.5, n_tasks, dtype=train_x.dtype)
    train_y = (3 * train_x[:, :1] + 2 * train_x[:, 1:] + phases).sin()
    train_y += 0.05 * torch.randn(train_y.shape, dtype=train_y.dtype, generator=generator)
    query = torch.rand(4, 2, dtype=train_x.dtype, generator=generator)
    start = perf_counter()
    model = KroneckerMultiTaskGP(train_x, train_y, rank=1, posterior_mode=mode)
    model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    model.eval()
    model.requires_grad_(False)
    fit_seconds = perf_counter() - start

    sampler = SobolQMCNormalSampler(torch.Size([32]), seed=seed)
    with torch.no_grad():
        start = perf_counter()
        posterior = model.posterior(query)
        mean, variance = posterior.mean, posterior.variance
        cold_seconds = perf_counter() - start
        start = perf_counter()
        samples = sampler(posterior)
        cold_sampling_seconds = perf_counter() - start
        prediction_times = []
        sampling_times = []
        for _ in range(5):
            start = perf_counter()
            posterior = model.posterior(query)
            _ = posterior.mean, posterior.variance
            prediction_times.append(perf_counter() - start)
            start = perf_counter()
            samples = sampler(posterior)
            sampling_times.append(perf_counter() - start)
        for value in (mean, variance, samples):
            assert torch.isfinite(value).all()
        assert mean.shape == variance.shape == (4, n_tasks)
        assert samples.shape == (32, 4, n_tasks)
    return {
        "mode": mode,
        "n_train": n_train,
        "n_tasks": n_tasks,
        "q": 4,
        "seed": seed,
        "fit_seconds": fit_seconds,
        "cold_prediction_seconds": cold_seconds,
        "cold_sampling_seconds": cold_sampling_seconds,
        "warm_prediction_seconds": prediction_times,
        "warm_sampling_seconds": sampling_times,
        "median_prediction_seconds": statistics.median(prediction_times),
        "median_sampling_seconds": statistics.median(sampling_times),
        "peak_rss_bytes": _peak_rss_bytes(),
        "mean": mean.tolist(),
        "variance": variance.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("native", "exact"))
    parser.add_argument("--n-train", type=int, default=16)
    parser.add_argument("--n-tasks", type=int, default=2)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(measure(args.worker, args.n_train, args.n_tasks), allow_nan=False))
        return
    rows = []
    comparisons = []
    for n_train, n_tasks in ((16, 2), (64, 4)):
        pair = {}
        for mode in ("native", "exact"):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                mode,
                "--n-train",
                str(n_train),
                "--n-tasks",
                str(n_tasks),
            ]
            completed = subprocess.run(command, check=True, capture_output=True, text=True)
            row = json.loads(completed.stdout)
            pair[mode] = row
            rows.append(row)
        comparisons.append(
            {
                "n_train": n_train,
                "n_tasks": n_tasks,
                "max_mean_difference": max(
                    abs(a - b)
                    for left, right in zip(
                        pair["native"]["mean"], pair["exact"]["mean"], strict=True
                    )
                    for a, b in zip(left, right, strict=True)
                ),
                "max_variance_difference": max(
                    abs(a - b)
                    for left, right in zip(
                        pair["native"]["variance"], pair["exact"]["variance"], strict=True
                    )
                    for a, b in zip(left, right, strict=True)
                ),
            }
        )
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "torch_version": torch.__version__,
                "dtype": "float64",
                "device": "cpu",
                "threads": 1,
                "fit_maxiter": 3,
                "sample_count": 32,
                "warm_repeats": 5,
                "rss_scope": "whole isolated process, including imports and fit",
                "rows": rows,
                "comparisons": comparisons,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
