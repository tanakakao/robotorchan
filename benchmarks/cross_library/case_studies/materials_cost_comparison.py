"""Replay coupled and partial measurements on the measured Ti-6Al-4V catalog."""

import argparse
import json
import multiprocessing as mp
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.models import ModelListGP
from botorch.utils.multi_objective.hypervolume import Hypervolume

from threadpoolctl import threadpool_limits

from robotorchan.acquisition.decoupled import qDecoupledExpectedPredictiveInformationGain
from robotorchan.workflow.cost_budget import CostBudget

from ..optimization.run import git_commit
from .materials_comparison import SOURCES, fit, load_catalog, normalized_targets

COSTS = {"equal": (1, 1), "strength_costly": (3, 1)}
METHODS = ("coupled_random", "partial_random", "coupled_epig", "partial_epig")
MASKS = ((True, True), (True, False), (False, True))
INITIAL, FULL_EQUIVALENTS, NOISE = 4, 10, 0.0025


def initial_ids(n, seed):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:INITIAL].tolist()


def actions(seen, costs, ledger, method):
    masks = MASKS[:1] if method.startswith("coupled") else MASKS
    for mask in masks:
        charge = sum(c for measured, c in zip(mask, costs, strict=True) if measured)
        if ledger.can_afford(charge):
            used = seen[:, torch.tensor(mask)].any(dim=1)
            for index in (~used).nonzero(as_tuple=True)[0].tolist():
                yield index, mask, charge


def models_for(x, y, seen, cache):
    models = []
    for output, column in enumerate(seen.T):
        indices = tuple(column.nonzero(as_tuple=True)[0].tolist())
        if output not in cache or cache[output][0] != indices:
            cache[output] = (
                indices,
                fit(x[list(indices)], y[list(indices), output : output + 1], upstream=False),
            )
        models.append(cache[output][1])
    return ModelListGP(*models).eval()


@torch.no_grad()
def choose_epig(model, x, available):
    terms = []
    for mask in dict.fromkeys(mask for _, mask, _ in available):
        entries = [(index, charge) for index, m, charge in available if m == mask]
        indices, charges = zip(*entries, strict=True)
        acquisition = qDecoupledExpectedPredictiveInformationGain(
            model,
            target_X=x,
            X_evaluation_mask=torch.tensor([mask]),
            observation_noise=x.new_full((2,), NOISE),
        )
        scores = acquisition(x[list(indices)].unsqueeze(1)) / x.new_tensor(charges)
        if scores.shape != (len(indices),) or not scores.isfinite().all():
            raise ArithmeticError("Invalid EPIG scores.")
        terms.extend(scores.tolist())
    return available[max(range(len(available)), key=terms.__getitem__)]


@torch.no_grad()
def portfolio(model, x):
    """Recommend three distinct settings from fixed objective weights."""
    weights = x.new_tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    scores = model.posterior(x).mean @ weights.T
    result = []
    for column in scores.T:
        column[result] = -torch.inf
        result.append(int(column.argmax()))
    return result


def trial(job):
    scenario, method, seed, root = job
    catalog = load_catalog("titanium", root)
    x = catalog.features
    y = normalized_targets("titanium", catalog.observed)
    costs = COSTS[scenario]
    ledger = CostBudget(FULL_EQUIVALENTS * sum(costs))
    seen = torch.zeros_like(y, dtype=torch.bool)
    rng = torch.Generator().manual_seed(seed + 10_000)
    row = dict(scenario=scenario, method=method, seed=seed, status="ok", history=[])
    cache = {}

    def measure(index, mask, charge):
        outputs = torch.tensor(mask)
        seen[index, outputs] = True
        ledger.record(charge)
        row["history"].append(
            dict(
                id=index,
                source_row=catalog.source_rows[index][0],
                mask=mask,
                values=[
                    v if measured else None
                    for v, measured in zip(catalog.observed[index].tolist(), mask, strict=True)
                ],
                charge=charge,
                spent=int(ledger.spent),
            )
        )

    torch.set_num_threads(1)
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            for index in initial_ids(len(x), seed):
                measure(index, MASKS[0], sum(costs))
            while available := list(actions(seen, costs, ledger, method)):
                torch.manual_seed(seed * 1_000 + len(row["history"]))
                if method.endswith("epig"):
                    choice = choose_epig(models_for(x, y, seen, cache), x, available)
                else:
                    choice = available[int(torch.randint(len(available), (), generator=rng))]
                measure(*choice)
            if not ledger.exhausted:
                raise RuntimeError("The evaluation budget was not exhausted.")
            torch.manual_seed(seed * 1_000 + len(row["history"]))
            recommendation = portfolio(models_for(x, y, seen, cache), x)
            row["recommended_ids"] = recommendation
            row["oracle_portfolio_hv"] = Hypervolume(y.new_zeros(2)).compute(y[recommendation])
        except (ModelFittingError, ValueError, RuntimeError, ArithmeticError) as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
    row["warnings"] = sorted({item.category.__name__ for item in caught})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 125)))
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use positive workers and unique nonnegative seeds.")
    catalog = load_catalog("titanium", args.data_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        commit=git_commit(),
        source=SOURCES["titanium"],
        candidates=len(catalog.features),
        seeds=args.seeds,
        methods=METHODS,
        costs=COSTS,
        full_equivalents=FULL_EQUIVALENTS,
        initial=INITIAL,
        epig_noise_variance=NOISE,
        workers=args.workers,
        threads_per_worker=1,
        os=platform.platform(),
        python=platform.python_version(),
        dtype="float64",
        packages={
            p: version(p)
            for p in ("torch", "botorch", "gpytorch", "openpyxl", "numpy", "scipy", "threadpoolctl")
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(c, m, s, args.data_dir) for c in COSTS for s in args.seeds for m in METHODS]
    with (
        mp.get_context("spawn").Pool(args.workers) as pool,
        (args.output / "trials.jsonl").open("w") as stream,
    ):
        for row in pool.imap(trial, jobs):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if row["status"] == "error":
                print(row["scenario"], row["method"], row["seed"], row["error"], flush=True)


if __name__ == "__main__":
    main()
