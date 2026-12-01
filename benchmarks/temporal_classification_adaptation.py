"""Compare categorical forecast calibration and refitting policies."""

import argparse
import json

from robotorchan.benchmarks.temporal_classification import KINDS, SCENARIOS
from robotorchan.benchmarks.temporal_classification_adaptation import (
    run_classification_adaptation_benchmark,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinds", default=",".join(KINDS))
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--initial-size", type=int, default=16)
    parser.add_argument("--fit-steps", type=int, default=5)
    parser.add_argument("--window-size", type=int, default=12)
    args = parser.parse_args()
    for seed in map(int, args.seeds.split(",")):
        for scenario in args.scenarios.split(","):
            for kind in args.kinds.split(","):
                rows = run_classification_adaptation_benchmark(
                    kind=kind,
                    scenario=scenario,
                    seed=seed,
                    n=args.n,
                    initial_size=args.initial_size,
                    fit_steps=args.fit_steps,
                    window_size=args.window_size,
                )
                for row in rows:
                    print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
