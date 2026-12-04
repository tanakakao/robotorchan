"""Compare probabilistic sklearn GP baselines on the original Phase 5 datasets."""

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
from surrogate_comparison import SURROGATE_PROFILE, TASKS
from threadpoolctl import threadpool_limits

from surrogates import evaluate_model, make_data

METHODS = {
    task: ("robotorchan_gp", "sklearn_gp", "sklearn_gp_ard")
    if task == "regression"
    else ("robotorchan_gp", "sklearn_gp")
    for task in TASKS
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 125)))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("Use unique seeds from 0 through 2**32 - 1.")
    script = Path(__file__).resolve()
    lock = script.parents[1] / "requirements" / "requirements-linux-x86_64-py312.lock"
    profile = SURROGATE_PROFILE.copy()
    epochs = profile.pop("epochs")
    config = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=script.parents[3], text=True
        ).strip(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            name: version(name) for name in ("torch", "gpytorch", "botorch", "scikit-learn")
        },
        "device": "cpu",
        "dtype": "float64",
        "numeric_threads": 1,
        "seeds": args.seeds,
        "profile": SURROGATE_PROFILE,
        "tasks": TASKS,
        "methods": METHODS,
        "sklearn_kernel": "ConstantKernel * Matern(2.5), length scale starts at 0.4",
        "sklearn_ard": "Regression sensitivity with one length scale per feature",
        "sklearn_regression": "WhiteKernel starts at 0.05; normalize_y=True",
        "sklearn_classification": "Laplace approximation; one-vs-rest for three labels",
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.set_num_threads(1)
    with (args.output_dir / "results.jsonl").open("x", buffering=1) as out, threadpool_limits(1):
        for seed in args.seeds:
            for task in TASKS:
                data = make_data(task, seed, **profile)
                for method in METHODS[task]:
                    for row in evaluate_model(task, method, seed, epochs, data):
                        out.write(json.dumps({**profile, **row}, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
