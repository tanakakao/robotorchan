"""Run online GP benchmark and emit one JSON record per method/scenario/seed."""

import argparse
import json

from robotorchan.benchmarks.temporal_online import METHODS, SCENARIOS, run_online_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--initial-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--num-inducing", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--half-life", type=float, default=0.2)
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for scenario in args.scenarios.split(","):
            for method in args.methods.split(","):
                result = run_online_benchmark(
                    method=method,
                    scenario=scenario,
                    seed=seed,
                    n=args.n,
                    initial_size=args.initial_size,
                    batch_size=args.batch_size,
                    window_size=args.window_size,
                    num_inducing=args.num_inducing,
                    epochs=args.epochs,
                    half_life=args.half_life,
                )
                print(json.dumps(result.summary(), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
