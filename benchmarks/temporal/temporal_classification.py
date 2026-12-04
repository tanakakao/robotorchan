"""Run paired temporal classification experiments and emit JSON Lines."""

import argparse
import json

from robotorchan.benchmarks.temporal_classification import (
    KINDS,
    METHODS,
    SCENARIOS,
    classification_benchmark_summary,
    run_classification_benchmark,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--kinds", default=",".join(KINDS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n", type=int, default=48)
    parser.add_argument("--initial-size", type=int, default=24)
    parser.add_argument("--horizons", type=int, default=3)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--fit-steps", type=int, default=8)
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for scenario in args.scenarios.split(","):
            for kind in args.kinds.split(","):
                for method in args.methods.split(","):
                    result = run_classification_benchmark(
                        method=method,
                        scenario=scenario,
                        kind=kind,
                        seed=seed,
                        n=args.n,
                        initial_size=args.initial_size,
                        horizons=args.horizons,
                        stride=args.stride,
                        num_samples=args.num_samples,
                        fit_steps=args.fit_steps,
                    )
                    row = classification_benchmark_summary(result, method)
                    row.update(seed=seed, scenario=scenario, kind=kind)
                    print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
