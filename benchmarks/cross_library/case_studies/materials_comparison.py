"""Compare BO strategies on measured composition and process catalogs."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import warnings
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from botorch.acquisition.analytic import LogExpectedImprovement, UpperConfidenceBound
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.generation.sampling import MaxPosteriorSampling
from botorch.models import ModelListGP
from botorch.models import SingleTaskGP as BoTorchGP
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning,
)
from botorch.utils.multi_objective.hypervolume import Hypervolume
from gpytorch.mlls import ExactMarginalLogLikelihood

from threadpoolctl import threadpool_limits

from robotorchan.models import SingleTaskGP

from ..optimization.run import git_commit

SOURCES = {
    "supercon": (
        "supercon.zip",
        "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip",
        "87f4490d73390ff94ee01dbf0d7d32abc80b22f2c803d471765cfc46a9f6371e",
    ),
    "titanium": (
        "titanium.xlsx",
        "https://zenodo.org/records/6587905/files/Ti-6Al-4V%20PSP%20feature%20table.xlsx?download=1",
        "82d1ce6965246604eba5a7fa7314b7b4a8957863db1e7284ad5558e6d4ac8af9",
    ),
}
METHODS = {
    "supercon": ("random", "ei", "botorch_ei", "ucb", "thompson"),
    "titanium": ("random", "weighted_ei", "ehvi", "botorch_ehvi"),
}
ELEMENTS = ["Y", "Ba", "Cu", "O"]
INITIAL, BUDGET, FIT_MAXITER, MC_SAMPLES = 6, 16, 40, 32
RAW_REFERENCE, SCALE, DIRECTIONS = (800.0, 20.0), (400.0, 20.0), (1.0, -1.0)


@dataclass(frozen=True)
class Catalog:
    features: torch.Tensor
    observed: torch.Tensor
    source_rows: tuple[tuple[int, ...], ...]
    source_count: int


def source_file(case, root):
    filename, url, digest = SOURCES[case]
    path = root / filename
    if path.exists():
        contents = path.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            contents = response.read(20_000_000)
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"Source checksum mismatch for {filename}.")
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(contents)
    return path


def supercon_data(path):
    with ZipFile(path) as archive, archive.open("unique_m.csv") as file:
        table = pd.read_csv(file)
    elements = table.drop(columns=["material", "critical_temp"])
    eligible = elements[ELEMENTS].gt(0).all(axis=1) & elements.gt(0).sum(axis=1).eq(4)
    fractions = elements.loc[eligible, ELEMENTS]
    candidates = fractions.div(fractions.sum(axis=1), axis=0).round(8)
    candidates["kelvin"] = table.loc[eligible, "critical_temp"]
    candidates["source_row"] = candidates.index + 1
    groups = candidates.groupby(ELEMENTS, sort=True)
    means = groups["kelvin"].mean()
    source_rows = tuple(tuple(rows) for rows in groups["source_row"].agg(list))
    return (
        means.index.to_frame(index=False).to_numpy(dtype=np.float64),
        means.to_numpy(dtype=np.float64, copy=True)[:, None],
        source_rows,
        len(candidates),
    )


def titanium_data(path):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["PSP linkage"]
        rows = [
            (i, row[2], row[3], row[33], row[23])
            for i, row in enumerate(sheet.values, 1)
            if type(row[1]) is int
        ]
    finally:
        workbook.close()
    if len(rows) != 42:
        raise ValueError("Expected 42 measured titanium process settings.")
    complete = [row for row in rows if row[-1] is not None and row[-2] is not None]
    array = np.array([row[1:] for row in complete], dtype=np.float64)
    return array[:, :2], array[:, 2:], tuple((row[0],) for row in complete), len(rows)


@cache
def load_catalog(case, root):
    path = source_file(case, root)
    x, y, rows, source_count = supercon_data(path) if case == "supercon" else titanium_data(path)
    lo, hi = x.min(axis=0), x.max(axis=0)
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(hi <= lo)
        or len(np.unique(x, axis=0)) != len(x)
    ):
        raise ValueError("Invalid catalog features or outcomes.")
    return Catalog(torch.from_numpy((x - lo) / (hi - lo)), torch.from_numpy(y), rows, source_count)


def fit(train_x, train_y, *, upstream):
    if upstream:
        model = BoTorchGP(train_x, train_y)
        fit_gpytorch_mll(
            ExactMarginalLogLikelihood(model.likelihood, model),
            optimizer_kwargs={"options": {"maxiter": FIT_MAXITER}},
        )
    else:
        model = SingleTaskGP(train_x, train_y)
        model.fit(optimizer_kwargs={"options": {"maxiter": FIT_MAXITER}})
    return model.eval()


def choose(method, train_x, train_y, available_x, seed, rng):
    if method == "random":
        return int(torch.randint(len(available_x), (), generator=rng))
    if method == "weighted_ei":
        weight = torch.rand((), dtype=train_y.dtype, generator=rng)
        train_y = (train_y[:, 0] * weight + train_y[:, 1] * (1 - weight)).unsqueeze(1)
    upstream = method.startswith("botorch_")
    models = [fit(train_x, y, upstream=upstream) for y in train_y.split(1, dim=1)]
    model = models[0]
    if method == "thompson":
        with torch.no_grad():
            # One joint draw over the discrete unmeasured catalog.
            candidate = MaxPosteriorSampling(model, replacement=False)(available_x, num_samples=1)
        (index,) = (available_x == candidate).all(dim=-1).nonzero(as_tuple=True)[0].tolist()
        return index
    if method == "ucb":
        acquisition = UpperConfidenceBound(model, beta=2.0)
    elif method.endswith("ehvi"):
        reference = train_y.new_zeros(2)
        partition = FastNondominatedPartitioning(ref_point=reference, Y=train_y)
        acquisition = qLogExpectedHypervolumeImprovement(
            ModelListGP(*models),
            ref_point=reference.tolist(),
            partitioning=partition,
            sampler=SobolQMCNormalSampler(torch.Size([MC_SAMPLES]), seed=seed),
        )
    else:
        acquisition = LogExpectedImprovement(model, best_f=train_y.max())
    with torch.no_grad():
        scores = acquisition(available_x.unsqueeze(-2))
    if scores.shape != (len(available_x),) or not scores.isfinite().all():
        raise FloatingPointError("Invalid finite-pool acquisition values.")
    return int(scores.argmax())


def normalized_targets(case, observed):
    if case == "supercon":
        return observed
    return (
        (observed - observed.new_tensor(RAW_REFERENCE))
        * observed.new_tensor(DIRECTIONS)
        / observed.new_tensor(SCALE)
    )


def indicator(case, y):
    if case == "supercon":
        return y.max().item()
    return Hypervolume(y.new_zeros(2)).compute(y)


def trial(job):
    case, method, seed, data_dir = job
    catalog = load_catalog(case, data_dir)
    torch.set_num_threads(1)
    design = torch.Generator().manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 10_000)
    selected = torch.randperm(len(catalog.features), generator=design)[:INITIAL].tolist()
    x, observed = catalog.features, catalog.observed
    y = normalized_targets(case, observed)
    row = {"case": case, "method": method, "seed": seed, "status": "ok", "history": []}

    def record(index, seconds):
        row["history"].append(
            {
                "id": index,
                "source_rows": catalog.source_rows[index],
                "outcomes": observed[index].tolist(),
                "proposal_seconds": seconds,
            }
        )

    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            for i in selected:
                record(i, None)
            for step in range(INITIAL, BUDGET):
                torch.manual_seed(seed * 101 + step)
                remaining = torch.ones(len(x), dtype=torch.bool)
                remaining[selected] = False
                available = remaining.nonzero(as_tuple=True)[0]
                started = perf_counter()
                offset = choose(
                    method, x[selected], y[selected], x[available], seed * 101 + step, rng
                )
                index = int(available[offset])
                selected.append(index)
                record(index, perf_counter() - started)
        except (ModelFittingError, ValueError, RuntimeError, ArithmeticError) as error:
            row.update(status="error", error_type=type(error).__name__, error=str(error))
    row["warnings"] = sorted({w.category.__name__ for w in caught})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 125)))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(set(args.seeds)) != len(args.seeds)
        or not all(0 <= seed < 1_000_000 for seed in args.seeds)
    ):
        parser.error("Use unique seeds in [0, 1000000) and a positive worker count.")
    torch.set_num_threads(1)
    catalogs = {case: load_catalog(case, args.data_dir) for case in METHODS}
    if any(len(catalog.features) < BUDGET for catalog in catalogs.values()):
        parser.error("Candidate catalog is smaller than the budget.")
    folder = Path(__file__).resolve().parents[1] / "requirements"
    locks = ("requirements-linux-x86_64-py312.lock", "requirements-materials.lock")
    manifest = {
        "commit": git_commit(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {k: version(k) for k in ("torch", "botorch", "openpyxl", "pandas", "numpy")},
        "locks": {k: hashlib.sha256((folder / k).read_bytes()).hexdigest() for k in locks},
        "device": "cpu",
        "dtype": "float64",
        "workers": args.workers,
        "numeric_threads": 1,
        "seeds": args.seeds,
        "methods": METHODS,
        "initial": INITIAL,
        "budget": BUDGET,
        "maxiter": FIT_MAXITER,
        "mc_samples": MC_SAMPLES,
        "titanium_reference": RAW_REFERENCE,
        "titanium_scale": SCALE,
        "titanium_directions": DIRECTIONS,
        "cases": {
            case: {
                "source": SOURCES[case][1],
                "sha256": SOURCES[case][2],
                "candidate_count": len(catalog.features),
                "source_count": catalog.source_count,
                "best": indicator(case, normalized_targets(case, catalog.observed)),
            }
            for case, catalog in catalogs.items()
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [
        (case, method, seed, args.data_dir)
        for case in METHODS
        for seed in args.seeds
        for method in METHODS[case]
    ]
    with ExitStack() as stack:
        streams = {
            c: stack.enter_context((args.output / f"{c}.jsonl").open("x", buffering=1))
            for c in METHODS
        }
        workers = stack.enter_context(mp.get_context("spawn").Pool(args.workers))
        for row in workers.imap(trial, jobs, chunksize=1):
            streams[row["case"]].write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
