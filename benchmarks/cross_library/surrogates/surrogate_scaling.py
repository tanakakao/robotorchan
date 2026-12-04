"""Run matched surrogate scaling profiles, with one Linux process per fit."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import random
import resource
import subprocess
import sys
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import torch
from surrogate_comparison import SURROGATE_PROFILE, TASKS
from threadpoolctl import threadpool_limits

from surrogates import evaluate_model, make_data, model_methods

PROFILES = {
    "reference": SURROGATE_PROFILE,
    "n48": SURROGATE_PROFILE | {"n_train": 48},
    "n192": SURROGATE_PROFILE | {"n_train": 192},
    "d18": SURROGATE_PROFILE | {"dimension": 18},
    "noise030": SURROGATE_PROFILE | {"noise": 0.30},
}
DESIGN = (
    max(p["n_train"] for p in PROFILES.values()),
    max(p["dimension"] for p in PROFILES.values()),
)


def peak_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run_fit(spec):
    profile, task, method, seed = spec
    settings = PROFILES[profile].copy()
    epochs = settings.pop("epochs")
    random.seed(seed)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        data = make_data(task, seed, **settings, design=DESIGN)
        rows = list(evaluate_model(task, method, seed, epochs, data, rss=peak_rss_mib))
    peak = peak_rss_mib()
    return profile, [
        {**settings, **row, "profile": profile, "worker_peak_rss_mib": peak} for row in rows
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 125)))
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=list(PROFILES))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Peak RSS is measured in Linux workers.")
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Workers must be positive and seeds must be unique.")
    if len(set(args.profiles)) != len(args.profiles) or any(
        not 0 <= seed < 2**32 for seed in args.seeds
    ):
        parser.error("Use unique profiles and seeds from 0 through 2**32 - 1.")
    script = Path(__file__).resolve()
    root = script.parents[3]
    lock = script.parents[1] / "requirements" / "requirements-linux-x86_64-py312.lock"
    tasks = [
        (profile, task, method, seed)
        for seed in args.seeds
        for profile in args.profiles
        for task in TASKS
        for method in model_methods(task)
    ]
    manifest = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in ("torch", "botorch", "gpytorch", "scikit-learn", "scipy", "threadpoolctl")
        },
        "seeds": args.seeds,
        "profiles": {name: PROFILES[name] for name in args.profiles},
        "design": {"n_train": DESIGN[0], "dimension": DESIGN[1]},
        "device": "cpu",
        "dtype": "float64",
        "numeric_threads": 1,
        "workers": args.workers,
        "worker_start_method": "fork",
        "worker_fits_per_process": 1,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # The parent loads dependencies and performs no model fitting or tensor computation.
    context = mp.get_context("fork")
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context((args.output_dir / f"{name}.jsonl").open("x", buffering=1))
            for name in args.profiles
        }
        pool = stack.enter_context(context.Pool(args.workers, maxtasksperchild=1))
        for profile, rows in pool.imap(run_fit, tasks, chunksize=1):
            for row in rows:
                streams[profile].write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
