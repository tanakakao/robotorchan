"""Run paired forecasting benchmarks and emit JSON Lines."""

import argparse
import json
import platform
import subprocess
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import torch

from robotorchan.benchmarks.temporal_forecast import (
    METHODS,
    SCENARIOS,
    forecast_benchmark_summary,
    run_forecast_benchmark,
)


def revision():
    """Record the checkout revision when Git is available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n", type=int, default=36)
    parser.add_argument("--initial-size", type=int, default=20)
    parser.add_argument("--horizons", type=int, default=3)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--fit-steps", type=int, default=8)
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()
    settings = {
        "n": args.n,
        "initial_size": args.initial_size,
        "horizons": args.horizons,
        "stride": args.stride,
        "num_samples": args.num_samples,
        "fit_steps": args.fit_steps,
    }
    environment = {
        "revision": revision(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "versions": {
            name: version(name) for name in ("robotorchan", "torch", "botorch", "gpytorch")
        },
    }
    failed = False
    for seed in map(int, args.seeds.split(",")):
        for scenario in args.scenarios.split(","):
            for method in args.methods.split(","):
                row = {
                    "seed": seed,
                    "scenario": scenario,
                    "method": method,
                    "settings": settings,
                    "environment": environment,
                }
                started = time.perf_counter()
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    try:
                        result = run_forecast_benchmark(
                            method=method, scenario=scenario, seed=seed, **settings
                        )
                        summary = forecast_benchmark_summary(result, method)
                        json.dumps(summary, allow_nan=False)
                        row.update(summary, status="success")
                    except Exception as exc:
                        failed = True
                        row.update(
                            status="failed",
                            error_type=type(exc).__name__,
                            error=str(exc),
                        )
                row["elapsed_seconds"] = time.perf_counter() - started
                row["warnings"] = [
                    {"category": item.category.__name__, "message": str(item.message)}
                    for item in captured
                ]
                print(json.dumps(row, allow_nan=False), flush=True)
                if row["status"] == "failed" and not args.keep_going:
                    sys.exit(1)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
