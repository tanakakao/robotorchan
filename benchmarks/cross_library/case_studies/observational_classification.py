"""Compare label acquisition on measured ordinal wine quality and binary rice varieties."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import warnings
from functools import cache
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scipy.io import arff
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from threadpoolctl import threadpool_limits

from robotorchan.acquisition.active_learning.classification import PredictiveEntropy

from ..surrogates import classification_metrics, fit_classification_gp

UCI = "https://archive.ics.uci.edu/static/public/"
SOURCES = {
    "wine": (
        UCI + "186/wine+quality.zip",
        "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4",
        "winequality-red.csv",
    ),
    "rice": (
        UCI + "545/rice+cammeo+and+osmancik.zip",
        "fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9",
        "Rice_Cammeo_Osmancik.arff",
    ),
}
TASKS = {"wine": "ordinal", "rice": "binary"}
METHODS = ("gp_random", "gp_entropy", "logistic_random", "logistic_entropy")
INITIAL_PER_CLASS, ROUNDS, BATCH, EPOCHS, SPLIT_SEED = 4, 4, 4, 35, 914


@cache
def load(case, folder):
    url, digest, member = SOURCES[case]
    path = folder / f"{case}.zip"
    if path.is_file():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            raw = response.read(2_000_000)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected checksum for {path.name}.")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    with ZipFile(path) as archive:
        if case == "wine":
            with archive.open(member) as stream:
                table = pd.read_csv(stream, sep=";")
            y = np.digitize(table.pop("quality").to_numpy(), (6, 7))
            expected = (1599, 11)
        else:
            records, _ = arff.loadarff(StringIO(archive.read(member).decode("utf-8")))
            table = pd.DataFrame(records)
            y = table.pop("Class").map({b"Cammeo": 0, b"Osmancik": 1}).to_numpy()
            expected = (3810, 7)
    x = table.to_numpy(dtype=np.float64)
    if x.shape != expected or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Unexpected rows, features or labels for {case}.")
    # Keep identical feature rows in the same fold, including conflicting labels.
    groups = np.unique(x, axis=0, return_inverse=True)[1].reshape(-1)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    pool, test = next(split.split(x, y, groups=groups))
    scaled = StandardScaler().fit(x[pool]).transform(x)
    return torch.from_numpy(scaled), torch.from_numpy(y.astype(np.int64)), pool, test


def predictions(task, method, x, y, selected, test, candidates):
    if method.startswith("gp_"):
        model = fit_classification_gp(task, x[selected], y[selected], EPOCHS)
        model.eval()
        with torch.no_grad():
            probabilities = model.predict_proba(x[test].unsqueeze(-2)).reshape(len(test), -1)
            scores = (
                PredictiveEntropy(model)(x[candidates].unsqueeze(-2))
                if candidates is not None
                else None
            )
    else:
        model = LogisticRegression(C=1.0, max_iter=500).fit(x[selected], y[selected])
        probabilities = torch.from_numpy(model.predict_proba(x[test]))
        scores = None
        if candidates is not None:
            p = torch.from_numpy(model.predict_proba(x[candidates]))
            scores = -torch.special.xlogy(p, p).sum(dim=-1)
    n_classes = 3 if task == "ordinal" else 2
    if (
        probabilities.shape != (len(test), n_classes)
        or not probabilities.isfinite().all()
        or (probabilities < 0).any()
        or not torch.allclose(probabilities.sum(dim=-1), x.new_ones(len(test)))
    ):
        raise FloatingPointError("Invalid class probabilities.")
    return probabilities, scores


def trial(job):
    case, method, seed, folder = job
    x, y, pool, test = load(case, folder)
    design = np.random.default_rng(seed)
    choice = np.random.default_rng(seed + 10_000)
    selected = []
    for cls in sorted(y.unique().tolist()):
        selected.extend(
            design.choice(pool[y[pool].numpy() == cls], INITIAL_PER_CLASS, replace=False).tolist()
        )
    row = dict(case=case, method=method, seed=seed, status="ok", stages=[])
    torch.set_num_threads(1)
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            for step in range(ROUNDS + 1):
                torch.manual_seed(seed * 10_000 + step)
                available = np.setdiff1d(pool, selected)
                query = available if step < ROUNDS and method.endswith("entropy") else None
                prob, scores = predictions(TASKS[case], method, x, y, selected, test, query)
                row["stages"].append(
                    dict(
                        labels=len(selected),
                        new_ids=selected.copy() if not step else selected[-BATCH:],
                        metrics=classification_metrics(TASKS[case], y[test], prob),
                    )
                )
                if step == ROUNDS:
                    break
                if scores is None:
                    next_ids = choice.choice(available, size=BATCH, replace=False)
                else:
                    if scores.shape != (len(available),) or not scores.isfinite().all():
                        raise FloatingPointError("Invalid acquisition scores.")
                    next_ids = available[
                        scores.argsort(descending=True, stable=True)[:BATCH].numpy()
                    ]
                selected.extend(next_ids.tolist())
        except (ArithmeticError, RuntimeError, ValueError) as error:
            row.update(status="error", error=f"{type(error).__name__}: {error}")
    row["warnings"] = sorted({w.category.__name__ for w in caught})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(100, 125)))
    args = parser.parse_args()
    if args.workers < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive workers and unique nonnegative seeds.")
    splits = {}
    for case in SOURCES:
        x, y, pool, test = load(case, args.data_dir)
        splits[case] = dict(
            rows=len(x),
            features=x.shape[1],
            pool=len(pool),
            test=len(test),
            test_class_counts=torch.bincount(y[test]).tolist(),
        )
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        sources=SOURCES,
        tasks=TASKS,
        splits=splits,
        seeds=args.seeds,
        methods=METHODS,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        initial_per_class=INITIAL_PER_CLASS,
        rounds=ROUNDS,
        batch=BATCH,
        epochs=EPOCHS,
        split_seed=SPLIT_SEED,
        python=platform.python_version(),
        platform=platform.platform(),
        threads_per_worker=1,
        dtype="float64",
        workers=args.workers,
        packages={
            p: version(p)
            for p in ("torch", "botorch", "gpytorch", "numpy", "scipy", "pandas", "scikit-learn")
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [
        (case, method, seed, args.data_dir)
        for case in SOURCES
        for seed in args.seeds
        for method in METHODS
    ]
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.output / "trials.jsonl").open("w") as stream,
    ):
        for row in pool.imap(trial, jobs):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
