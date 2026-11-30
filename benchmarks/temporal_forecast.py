"""Run paired forecasting benchmarks and emit JSON Lines."""

import argparse
import json

from robotorchan.benchmarks.temporal_forecast import (
    METHODS,
    SCENARIOS,
    forecast_benchmark_summary,
    run_forecast_benchmark,
)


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
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for scenario in args.scenarios.split(","):
            for method in args.methods.split(","):
                result = run_forecast_benchmark(
                    method=method,
                    scenario=scenario,
                    seed=seed,
                    n=args.n,
                    initial_size=args.initial_size,
                    horizons=args.horizons,
                    stride=args.stride,
                    num_samples=args.num_samples,
                    fit_steps=args.fit_steps,
                )
                row = forecast_benchmark_summary(result, method)
                row.update(seed=seed, scenario=scenario)
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
