"""Replay budgeted Bayesian optimization on fixed public experimental design pools."""

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import platform
import warnings
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from botorch.acquisition.analytic import (
    LogConstrainedExpectedImprovement,
    LogExpectedImprovement,
    LogProbabilityOfFeasibility,
)
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP
from botorch.models import SingleTaskGP as BoTorchGP
from gpytorch.mlls import ExactMarginalLogLikelihood
from scipy.special import log_ndtr, ndtr

from robotorchan.models import SingleTaskGP

SOURCES = {
    "concrete": (
        "https://archive.ics.uci.edu/static/public/165/data.csv",
        "8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af",
    ),
    "energy": (
        "https://archive.ics.uci.edu/static/public/242/data.csv",
        "db44dbe453acd464b5cf65be2fb01a28aa9c5b2630300e65fbe28cde35f5d96f",
    ),
    "slump": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/slump/slump_test.data",
        "78cea9fbb28ad8fc17f389e216e724dc04642c6c363143e67f6bcb97e74525ee",
    ),
    "airfoil": (
        "https://archive.ics.uci.edu/static/public/291/data.csv",
        "0beffa51c5b1493960d046c7d512a67d06a7884df6db599408087ee2fc2fc18a",
    ),
    "yacht": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00243/yacht_hydrodynamics.data",
        "00dfecc0fc01ddd4c90b558a3ac11b246df8ebcfea130724223475a9a67f0ea1",
    ),
}
METHODS = ("random", "botorch", "robotorchan", "sklearn")
INITIAL = 8
BUDGET = 20
MAXITER = 40
AIRFOIL_SPEED = 71.3
AIRFOIL_FREQUENCIES = (1000, 2000, 4000)
YACHT_FROUDE = 0.4


@dataclass(frozen=True)
class OutcomeConstraint:
    name: str
    lower: float | None
    upper: float

    @property
    def bounds(self):
        return self.lower, self.upper


@dataclass(frozen=True)
class Pool:
    x: torch.Tensor
    # The first column is transformed to maximization, the optional second is a constrained outcome.
    y: torch.Tensor
    source_rows: tuple[tuple[int, ...], ...]
    objective_sign: int
    constraint: OutcomeConstraint | None

    def feasible(self, values):
        if self.constraint is None:
            return torch.ones_like(values[..., 0], dtype=torch.bool)
        lower = self.constraint.lower
        feasible = values[..., 1] <= self.constraint.upper
        return feasible if lower is None else feasible & (values[..., 1] >= lower)


def read_source(name, folder, *, snapshot=None):
    """Read a checksum-pinned source from the cache, a gzip snapshot, or its original URL."""
    url, digest = SOURCES[name]
    path = folder / f"{name}.csv"
    cached = path.exists()
    if cached:
        contents = path.read_bytes()
        origin = path
    elif snapshot is not None:
        contents = gzip.decompress(snapshot.read_bytes())
        origin = snapshot
    else:
        with urlopen(url, timeout=30) as response:
            contents = response.read(1_000_000)
        origin = url
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"Source checksum mismatch for {origin}.")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=folder, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(contents)
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    with BytesIO(contents) as source:
        table = (
            pd.read_csv(source, sep=r"\s+", header=None) if name == "yacht" else pd.read_csv(source)
        )
    if not np.isfinite(table.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"Nonfinite input in {path}.")
    return table


def load_pool(name, folder):
    return build_pool(name, read_source(name, folder))


def build_pool(name, table):
    """Apply the benchmark's filtering, aggregation, and input normalization."""
    table = table.assign(source_row=np.arange(1, len(table) + 1))
    if name == "concrete":
        columns = list(table.columns[:7])
        eligible = table.loc[table["Age"] == 28]
        grouped = eligible.groupby(columns, sort=True)
        strength = grouped["Concrete compressive strength"].mean()
        x = strength.index.to_frame(index=False).to_numpy(dtype=np.float64)
        y = strength.to_numpy(dtype=np.float64, copy=True)[:, None]
        source_rows = tuple(tuple(rows) for rows in grouped["source_row"].agg(list))
        sign, constraint = 1, None
    elif name == "energy":
        eligible = table.loc[table["X7"] >= 0.25]
        continuous = ["X1", "X2", "X3", "X4", "X5", "X7"]
        nominal = pd.get_dummies(eligible[["X6", "X8"]].astype(str), dtype=np.float64)
        x = np.column_stack((eligible[continuous].to_numpy(dtype=np.float64), nominal))
        y = np.column_stack((-eligible["Y2"], eligible["Y1"]))
        source_rows = tuple((int(row),) for row in eligible["source_row"])
        sign, constraint = -1, OutcomeConstraint("heating", None, 15.0)
    elif name == "slump":
        x = table.iloc[:, 1:8].to_numpy(dtype=np.float64)
        y = table[["Compressive Strength (28-day)(Mpa)", "SLUMP(cm)"]].to_numpy(
            dtype=np.float64, copy=True
        )
        source_rows = tuple((int(row),) for row in table["source_row"])
        sign, constraint = 1, OutcomeConstraint("slump", 10.0, 20.0)
    elif name == "airfoil":
        eligible = table.loc[
            (table["free-stream-velocity"] == AIRFOIL_SPEED)
            & table["frequency"].isin(AIRFOIL_FREQUENCIES)
        ]
        grouped = eligible.groupby(["attack-angle", "chord-length"], sort=True)
        complete = grouped.filter(
            lambda group: group["frequency"].nunique() == len(AIRFOIL_FREQUENCIES)
        )
        grouped = complete.groupby(["attack-angle", "chord-length"], sort=True)
        loudest = grouped["scaled-sound-pressure"].max()
        x = loudest.index.to_frame(index=False).to_numpy(dtype=np.float64)
        y = -loudest.to_numpy(dtype=np.float64)[:, None]
        source_rows = tuple(tuple(rows) for rows in grouped["source_row"].agg(list))
        sign, constraint = -1, None
    else:
        eligible = table.loc[table[5] == YACHT_FROUDE]
        x = eligible.iloc[:, :5].to_numpy(dtype=np.float64)
        y = -eligible[6].to_numpy(dtype=np.float64)[:, None]
        source_rows = tuple((int(row),) for row in eligible["source_row"])
        sign, constraint = -1, None
    lo, hi = x.min(axis=0), x.max(axis=0)
    if np.any(hi <= lo) or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Pool features must represent unique settings without constant columns.")
    return Pool(
        torch.from_numpy((x - lo) / (hi - lo)), torch.from_numpy(y), source_rows, sign, constraint
    )


def botorch_scores(method, train_x, train_y, candidates, constraint, best):
    cls = SingleTaskGP if method == "robotorchan" else BoTorchGP
    columns = (1,) if best is None else tuple(range(train_y.shape[-1]))
    models = []
    for column in columns:
        model = cls(train_x, train_y[:, column : column + 1])
        options = {"options": {"maxiter": MAXITER}}
        if method == "robotorchan":
            model.fit(optimizer_kwargs=options)
        else:
            fit_gpytorch_mll(
                ExactMarginalLogLikelihood(model.likelihood, model), optimizer_kwargs=options
            )
        models.append(model.eval())
    if best is None:
        acq = LogProbabilityOfFeasibility(models[0], constraints={0: constraint.bounds})
    elif constraint is None:
        acq = LogExpectedImprovement(models[0], best_f=best)
    else:
        acq = LogConstrainedExpectedImprovement(
            ModelListGP(*models), best_f=best, objective_index=0, constraints={1: constraint.bounds}
        )
    with torch.no_grad():
        return acq(candidates.unsqueeze(-2)).numpy()


def sklearn_prediction(train_x, train_y, candidates, seed):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    kernel = ConstantKernel() * Matern(length_scale=0.4, nu=2.5) + WhiteKernel(0.05)
    model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed)
    model.fit(train_x.numpy(), train_y.numpy())
    mean, std = model.predict(candidates.numpy(), return_std=True)
    return mean, np.maximum(std, 1e-12)


def sklearn_scores(train_x, train_y, candidates, constraint, best, seed):
    log_feasibility = 0.0
    if constraint is not None:
        mean, std = sklearn_prediction(train_x, train_y[:, 1], candidates, seed)
        upper = (constraint.upper - mean) / std
        log_feasibility = log_ndtr(upper)
        if constraint.lower is not None:
            lower = (constraint.lower - mean) / std
            log_large = np.where(lower > 0, log_ndtr(-lower), log_ndtr(upper))
            log_small = np.where(lower > 0, log_ndtr(-upper), log_ndtr(lower))
            log_feasibility = log_large + np.log(-np.expm1(log_small - log_large))
    if best is None:
        return log_feasibility
    mean, std = sklearn_prediction(train_x, train_y[:, 0], candidates, seed)
    z = (mean - best) / std
    scaled = z * ndtr(z) + np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    improvement = std * scaled
    return np.log(np.maximum(improvement, np.finfo(np.float64).tiny)) + log_feasibility


def trial(job):
    from threadpoolctl import threadpool_limits

    case, method, seed, folder, n_initial, budget = job
    torch.set_num_threads(1)
    pool = load_pool(case, folder)
    initial = torch.randperm(len(pool.x), generator=torch.Generator().manual_seed(seed))[:n_initial]
    rng = torch.Generator().manual_seed(seed + 10_000_000)
    observations = []
    row = dict(case=case, method=method, seed=seed, status="ok", history=observations)
    seen = torch.zeros(len(pool.x), dtype=torch.bool)
    best = None

    def reveal(index, *, policy, elapsed):
        nonlocal best
        if seen[index]:
            raise ValueError("Candidate has already been evaluated.")
        seen[index] = True
        values = pool.y[index]
        feasible = bool(pool.feasible(values))
        if feasible:
            best = values[0].item() if best is None else max(best, values[0].item())
        observations.append(
            {
                "id": index,
                "source_rows": pool.source_rows[index],
                "objective": pool.objective_sign * values[0].item(),
                **({pool.constraint.name: values[1].item()} if pool.constraint else {}),
                "feasible": feasible,
                "best_feasible": pool.objective_sign * best if best is not None else None,
                "policy": policy,
                "proposal_seconds": elapsed,
            }
        )

    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            for index in initial.tolist():
                reveal(index, policy="initial", elapsed=None)
            for step in range(n_initial, budget):
                torch.manual_seed(seed * 101 + step)
                remaining = (~seen).nonzero(as_tuple=True)[0]
                started = perf_counter()
                if method == "random":
                    chosen = torch.randint(len(remaining), (), generator=rng).item()
                    policy = "random"
                else:
                    # Preserve the order in which rows were observed.
                    sampled = [point["id"] for point in observations]
                    args = (
                        pool.x[sampled],
                        pool.y[sampled],
                        pool.x[remaining],
                        pool.constraint,
                        best,
                    )
                    score = (
                        sklearn_scores(*args, seed)
                        if method == "sklearn"
                        else botorch_scores(method, *args)
                    )
                    if score.shape != (len(remaining),) or not np.isfinite(score).all():
                        raise FloatingPointError("Invalid score for available candidates.")
                    chosen = int(score.argmax())
                    policy = "feasibility" if best is None else "improvement"
                reveal(int(remaining[chosen]), policy=policy, elapsed=perf_counter() - started)
        except (ModelFittingError, ValueError, RuntimeError, ArithmeticError) as error:
            row.update(status="error", error_type=type(error).__name__, error=str(error))
    row["warning_types"] = sorted({w.category.__name__ for w in caught})
    return row


def main():
    from ..optimization.run import git_commit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(100, 125)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--cases", nargs="+", choices=tuple(SOURCES), default=["concrete", "energy"]
    )
    parser.add_argument("--initial", type=int, default=INITIAL)
    parser.add_argument("--budget", type=int, default=BUDGET)
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(set(args.seeds)) != len(args.seeds)
        or not all(0 <= seed < 1_000_000 for seed in args.seeds)
    ):
        parser.error("Use unique seeds in [0, 1000000) and a positive worker count.")
    torch.set_num_threads(1)
    if len(set(args.cases)) != len(args.cases) or not 2 <= args.initial < args.budget:
        parser.error("Select distinct cases and use 2 <= initial < budget.")
    cases = {name: load_pool(name, args.data_dir) for name in args.cases}
    if any(len(pool.x) < args.budget for pool in cases.values()):
        parser.error("The budget exceeds at least one candidate pool.")
    requirements = Path(__file__).resolve().parents[1] / "requirements"
    lock = requirements / "requirements-linux-x86_64-py312.lock"
    manifest = {
        "commit": git_commit(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in ("numpy", "pandas", "torch", "botorch", "gpytorch", "scikit-learn", "scipy")
        },
        "workers": args.workers,
        "numeric_threads": 1,
        "device": "cpu",
        "dtype": "float64",
        "seeds": args.seeds,
        "methods": METHODS,
        "initial": args.initial,
        "budget": args.budget,
        "gp_fit_maxiter": MAXITER,
        "cases": {
            name: {
                "url": SOURCES[name][0],
                "source_sha256": SOURCES[name][1],
                "candidates": len(pool.x),
                "feature_width": pool.x.shape[1],
                "feasible_candidates": int(pool.feasible(pool.y).sum()),
                "constraint": (
                    {"name": pool.constraint.name, "bounds": pool.constraint.bounds}
                    if pool.constraint
                    else None
                ),
                "objective_sign": pool.objective_sign,
                "pool_best": pool.objective_sign * pool.y[pool.feasible(pool.y), 0].max().item(),
            }
            for name, pool in cases.items()
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [
        (name, method, seed, args.data_dir, args.initial, args.budget)
        for name in cases
        for seed in args.seeds
        for method in METHODS
    ]
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context((args.output / f"{name}.jsonl").open("x", buffering=1))
            for name in cases
        }
        workers = stack.enter_context(
            mp.get_context("spawn").Pool(args.workers, maxtasksperchild=25)
        )
        for row in workers.imap(trial, jobs, chunksize=1):
            streams[row["case"]].write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
