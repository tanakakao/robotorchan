"""Run the standalone Phase 5 regression, classification and optimizer comparisons."""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

TASKS = ("regression", "binary", "multiclass", "ordinal")
SURROGATE_PROFILE = {"n_train": 96, "n_test": 128, "dimension": 6, "noise": 0.15, "epochs": 60}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--suite", choices=("both", "surrogate", "optimizer"), default="both")
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("Seeds must be unique integers from 0 through 2**32 - 1.")

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from acquisition_optimizers import run as optimize

    import surrogates

    torch.set_num_threads(1)
    optimizer_profile = {"n_train": 32, "dimension": 5, "q": [1, 4]}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    requirements = Path(__file__).resolve().parents[1] / "requirements"
    lock = requirements / "requirements-linux-x86_64-py312.lock"
    manifest = {
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in ("torch", "botorch", "gpytorch", "scikit-learn", "scipy")
        },
        "dtype": "float64",
        "device": "cpu",
        "numeric_threads": 1,
        "suite": args.suite,
        "seeds": args.seeds,
        "surrogate": SURROGATE_PROFILE,
        "optimizer": optimizer_profile,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (args.output_dir / "results.jsonl").open("x", buffering=1) as out, threadpool_limits(1):
        for seed in args.seeds:
            random.seed(seed)
            if args.suite in ("both", "surrogate"):
                for task in TASKS:
                    for row in surrogates.run(task, seed, **SURROGATE_PROFILE):
                        out.write(json.dumps(row, allow_nan=False) + "\n")
            if args.suite in ("both", "optimizer"):
                for q in optimizer_profile["q"]:
                    for row in optimize(
                        seed, optimizer_profile["dimension"], q, optimizer_profile["n_train"]
                    ):
                        out.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
