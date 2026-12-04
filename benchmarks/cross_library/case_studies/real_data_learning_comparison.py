"""Run real-data multiclass active learning and high-dimensional BO."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import warnings
from functools import cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.exceptions.errors import ModelFittingError

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from threadpoolctl import threadpool_limits

from robotorchan.acquisition.active_learning.classification import PredictiveEntropy
from robotorchan.models import PCAGP, PLSGP, SingleTaskGP
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)

from ..optimization.run import git_commit
from ..surrogates import classification_metrics

SOURCES = {
    "steel": (
        "steel.zip",
        "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip",
        "cb8eb9859198b63f053e443513036b401746fa517ef58bd17c846c6741c93919",
    ),
    "descriptors": (
        "supercon.zip",
        "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip",
        "87f4490d73390ff94ee01dbf0d7d32abc80b22f2c803d471765cfc46a9f6371e",
    ),
}
METHODS = {
    "steel": ("gp_random", "gp_entropy", "logistic_random", "logistic_entropy"),
    "descriptors": ("random", "raw_logei", "pca_logei", "pls_logei"),
}
SETTINGS = {
    "steel": {"initial": 14, "budget": 38, "batch": 4},
    "descriptors": {"initial": 8, "budget": 20, "batch": 1},
}
DESIGN_SEED, CATALOG_SIZE, COMPONENTS = 914, 512, 4
EPOCHS, CLASSES, FIT_MAXITER = 40, 7, 40


@cache
def load(case, folder):
    filename, url, digest = SOURCES[case]
    path = folder / filename
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            raw = response.read(20_000_000)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected data checksum for {filename}.")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if case == "steel":
        with ZipFile(path) as archive, archive.open("Faults.NNA") as stream:
            data = np.loadtxt(stream)
        classes = data[:, 27:]
        if (
            data.shape != (1941, 34)
            or not np.isin(classes, [0, 1]).all()
            or not (classes.sum(axis=1) == 1).all()
        ):
            raise ValueError("Steel records must have exactly one of seven labels.")
        return torch.from_numpy(data[:, :27].copy()), torch.from_numpy(classes.argmax(axis=1))
    table = descriptor_table(path)
    values = table.drop(columns="critical_temp").to_numpy()
    span = np.ptp(values, axis=0)
    x = (values - values.min(axis=0)) / np.where(span == 0, 1, span)
    y = table[["critical_temp"]].to_numpy(copy=True)
    return torch.from_numpy(x), torch.from_numpy(y)


def descriptor_table(path):
    """Return the published 512-candidate table in its original feature units."""
    with ZipFile(path) as archive, archive.open("train.csv") as stream:
        data = pd.read_csv(stream)
    features = list(data.drop(columns="critical_temp"))
    if data.shape != (21263, 82) or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Unexpected superconductor descriptor records.")
    grouped = data.groupby(features, sort=True, as_index=False)["critical_temp"].mean()
    indices = np.random.default_rng(DESIGN_SEED).choice(
        len(grouped), size=CATALOG_SIZE, replace=False
    )
    return grouped.iloc[np.sort(indices)]


def design(case, x, y, seed):
    if case == "steel":
        pool, test = train_test_split(
            np.arange(len(x)), test_size=0.2, random_state=DESIGN_SEED, stratify=y
        )
        pool, test = torch.from_numpy(np.sort(pool)), torch.from_numpy(np.sort(test))
        rng = torch.Generator().manual_seed(seed)
        initial = []
        for label in range(CLASSES):
            ids = pool[y[pool] == label]
            initial.extend(ids[torch.randperm(len(ids), generator=rng)[:2]].tolist())
        return pool, test, initial
    pool = torch.arange(len(x))
    rng = torch.Generator().manual_seed(seed)
    return pool, None, torch.randperm(len(x), generator=rng)[: SETTINGS[case]["initial"]].tolist()


def steel_step(method, x, train_y, selected, test, candidates):
    if method.startswith("gp_"):
        model = MulticlassSingleTaskGPClassifier(
            x[selected], train_y, num_classes=CLASSES, inducing_points=min(24, len(selected))
        )
        model.fit(epochs=EPOCHS)
        model.eval()
        acquisition = PredictiveEntropy(model)
        with torch.no_grad():
            # Treat examples as independent q=1 inputs to estimate marginal probabilities.
            probabilities = model.predict_proba(x[test].unsqueeze(-2)).squeeze(-2)
            scores = acquisition(x[candidates].unsqueeze(-2)) if candidates is not None else None
    else:
        model = LogisticRegression(C=1.0, max_iter=500).fit(x[selected], train_y)
        probabilities = torch.from_numpy(model.predict_proba(x[test]))
        scores = None
        if candidates is not None:
            p = torch.from_numpy(model.predict_proba(x[candidates]))
            scores = -torch.special.xlogy(p, p).sum(dim=-1)
    if not probabilities.isfinite().all() or not torch.allclose(
        probabilities.sum(dim=-1), torch.ones(len(test), dtype=x.dtype)
    ):
        raise FloatingPointError("Invalid class probabilities.")
    return probabilities, scores


def bo_scores(method, x, train_y, selected, candidates):
    model_class = {"raw_logei": SingleTaskGP, "pca_logei": PCAGP, "pls_logei": PLSGP}[method]
    kwargs = {} if method == "raw_logei" else {"n_components": COMPONENTS}
    model = model_class(x[selected], train_y, **kwargs)
    model.fit(optimizer_kwargs={"options": {"maxiter": FIT_MAXITER}})
    model.eval()
    with torch.no_grad():
        return LogExpectedImprovement(model, best_f=train_y.max())(x[candidates].unsqueeze(-2))


def trial(job):
    case, method, seed, folder = job
    raw_x, y = load(case, folder)
    pool, test, selected = design(case, raw_x, y, seed)
    x = raw_x
    if case == "steel":
        x = torch.from_numpy(StandardScaler().fit(raw_x[pool]).transform(raw_x))
    budget, batch = SETTINGS[case]["budget"], SETTINGS[case]["batch"]
    rng = torch.Generator().manual_seed(seed + 10_000)
    row = dict(case=case, method=method, seed=seed, status="ok", stages=[])
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            while True:
                n = len(selected)
                candidates = pool[~torch.isin(pool, torch.tensor(selected))]
                torch.manual_seed(seed * 10_000 + n)
                started = perf_counter()
                scores = None
                train_y = y[selected]
                if case == "steel":
                    query = candidates if n < budget and method.endswith("_entropy") else None
                    probabilities, scores = steel_step(method, x, train_y, selected, test, query)
                    metrics = classification_metrics("multiclass", y[test], probabilities)
                else:
                    metrics = {"gap_kelvin": (y.max() - train_y.max()).item()}
                    if n < budget and method != "random":
                        scores = bo_scores(method, x, train_y, selected, candidates)
                row["stages"].append(
                    dict(
                        evaluations=n,
                        new_ids=selected.copy()
                        if n == SETTINGS[case]["initial"]
                        else selected[-batch:],
                        metrics=metrics,
                        stage_seconds=perf_counter() - started,
                    )
                )
                if n == budget:
                    break
                if scores is None:
                    positions = torch.randperm(len(candidates), generator=rng)[:batch]
                else:
                    if scores.shape != candidates.shape or not scores.isfinite().all():
                        raise FloatingPointError("Invalid pool scores.")
                    positions = scores.argsort(descending=True, stable=True)[:batch]
                selected.extend(candidates[positions].tolist())
        except (RuntimeError, ValueError, FloatingPointError, ModelFittingError) as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        row["warnings"] = sorted({item.category.__name__ for item in caught})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed-count", type=int, default=25)
    args = parser.parse_args()
    if args.workers < 1 or not 1 <= args.seed_count <= 25:
        parser.error("Use positive workers and 1 to 25 seeds.")
    seeds = list(range(100, 100 + args.seed_count))
    sizes = {case: list(load(case, args.data_dir)[0].shape) for case in METHODS}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        commit=git_commit(),
        methods=METHODS,
        settings=SETTINGS,
        shapes=sizes,
        seeds=seeds,
        sources=SOURCES,
        design_seed=DESIGN_SEED,
        components=COMPONENTS,
        epochs=EPOCHS,
        gp_fit_maxiter=FIT_MAXITER,
        platform=platform.platform(),
        python=platform.python_version(),
        cpu=platform.processor(),
        threads_per_worker=1,
        workers=args.workers,
        dtype="float64",
        packages={
            name: version(name)
            for name in ("torch", "botorch", "gpytorch", "numpy", "scipy", "scikit-learn", "pandas")
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with mp.get_context("spawn").Pool(args.workers) as workers:
        for case, methods in METHODS.items():
            jobs = [(case, m, s, args.data_dir) for s in seeds for m in methods]
            with (args.output / f"{case}.jsonl").open("w") as stream:
                for row in workers.imap(trial, jobs):
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    if row["status"] == "error":
                        print(row["case"], row["method"], row["seed"], row["error"], flush=True)


if __name__ == "__main__":
    main()
