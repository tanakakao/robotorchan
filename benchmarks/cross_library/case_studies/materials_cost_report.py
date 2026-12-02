"""Audit partial-measurement histories and summarize equal-budget comparisons."""

import argparse
import json
from collections import defaultdict
from math import isclose
from pathlib import Path

import torch
from advanced_bo_comparison_report import distribution
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from comparison_summary import write_csv
from materials_comparison import SOURCES, load_catalog, normalized_targets
from materials_cost_comparison import (
    COSTS,
    FULL_EQUIVALENTS,
    INITIAL,
    METHODS,
    NOISE,
    actions,
    initial_ids,
)

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap
from robotorchan.workflow.cost_budget import CostBudget

CONTRASTS = (
    ("partial_epig", "coupled_epig"),
    ("partial_random", "coupled_random"),
    ("coupled_epig", "coupled_random"),
    ("partial_epig", "partial_random"),
)
LABELS = {
    "coupled_random": "Random / coupled",
    "partial_random": "Random / partial",
    "coupled_epig": "EPIG / coupled",
    "partial_epig": "EPIG / partial",
}
TITLES = {
    "equal": "Strength : roughness = 1 : 1",
    "strength_costly": "Strength : roughness = 3 : 1",
}


def verify(row, catalog, y):
    scenario, method, seed = row["scenario"], row["method"], row["seed"]
    costs = COSTS[scenario]
    ledger = CostBudget(FULL_EQUIVALENTS * sum(costs))
    seen = torch.zeros_like(y, dtype=torch.bool)
    hv = Hypervolume(y.new_zeros(2))
    optimum = hv.compute(y)
    pareto = is_non_dominated(y)
    initial = initial_ids(len(y), seed)
    history = row["history"]
    if row["status"] not in {"ok", "error"} or (row["status"] == "error" and not row.get("error")):
        raise ValueError("Invalid outcome.")
    curve = {}
    for step, point in enumerate(history):
        mask = tuple(point["mask"])
        index = point["id"]
        action = (index, mask, point["charge"])
        if (
            type(index) is not int
            or type(point["charge"]) is not int
            or any(type(m) is not bool for m in mask)
            or action not in set(actions(seen, costs, ledger, method))
            or (step < INITIAL and (index != initial[step] or mask != (True, True)))
            or point["source_row"] != catalog.source_rows[index][0]
        ):
            raise ValueError("Invalid, unaffordable, repeated, or mismatched measurement.")
        expected = [
            v if measured else None
            for v, measured in zip(catalog.observed[index].tolist(), mask, strict=True)
        ]
        if point["values"] != expected:
            raise ValueError("Outcome differs from source or discloses an unmeasured output.")
        ledger.record(point["charge"])
        if point["spent"] != ledger.spent:
            raise ValueError("Invalid cumulative spending.")
        seen[index, torch.tensor(mask)] = True
        if step >= INITIAL - 1:
            curve[int(ledger.spent)] = optimum - hv.compute(y[seen.all(dim=1)])
    if row["status"] == "error":
        return None
    if len(history) < INITIAL or not ledger.exhausted:
        raise ValueError("A completed trial must exhaust the shared budget.")
    ids = row["recommended_ids"]
    if (
        len(ids) != 3
        or len(set(ids)) != 3
        or any(type(i) is not int or not 0 <= i < len(y) for i in ids)
    ):
        raise ValueError("Invalid recommendation IDs.")
    oracle = hv.compute(y[ids])
    if not isclose(oracle, row["oracle_portfolio_hv"], abs_tol=1e-12):
        raise ValueError("Oracle score differs from source.")
    return curve, dict(
        confirmed_gap=curve[int(ledger.spent)],
        oracle_portfolio_hv=oracle,
        complete_settings=int(seen.all(dim=1).sum()),
        confirmed_pareto=int((seen.all(dim=1) & pareto).sum()),
        strength_measurements=int(seen[:, 0].sum()),
        roughness_measurements=int(seen[:, 1].sum()),
    )


def aggregate(records, seeds):
    summary, curves, pairs = [], [], []
    for scenario, costs in COSTS.items():
        complete = defaultdict(dict)
        for method in METHODS:
            for seed in seeds:
                result = records[scenario, method, seed]
                if result is not None:
                    complete[method][seed] = result
            cohort = complete[method]
            if not cohort:
                summary.append(
                    dict(
                        scenario=scenario,
                        method=method,
                        metric="confirmed_gap",
                        planned=len(seeds),
                        completed=0,
                        **distribution([]),
                    )
                )
                continue
            for metric in next(iter(cohort.values()))[1]:
                samples = [scores[metric] for _, scores in cohort.values()]
                summary.append(
                    dict(
                        scenario=scenario,
                        method=method,
                        metric=metric,
                        planned=len(seeds),
                        completed=len(cohort),
                        **distribution(samples),
                    )
                )
            for cost in range(INITIAL * sum(costs), FULL_EQUIVALENTS * sum(costs) + 1):
                samples = [
                    curve[max(c for c in curve if c <= cost)] for curve, _ in cohort.values()
                ]
                curves.append(
                    dict(
                        scenario=scenario,
                        method=method,
                        cost=cost,
                        completed=len(cohort),
                        **distribution(samples),
                    )
                )
        for phase, baseline in CONTRASTS:
            a, b = complete[phase], complete[baseline]
            common = sorted(a.keys() & b.keys())
            if len(common) < 2:
                continue
            for metric in ("confirmed_gap", "oracle_portfolio_hv"):
                samples = [
                    {
                        seed: torch.tensor([cohort[seed][1][metric]], dtype=torch.double)
                        for seed in common
                    }
                    for cohort in (a, b)
                ]
                diff = compare_paired_bootstrap(*samples, n_resamples=10_000).difference
                pairs.append(
                    dict(
                        scenario=scenario,
                        method=phase,
                        baseline=baseline,
                        metric=metric,
                        pairs=len(common),
                        mean_difference=diff.mean.item(),
                        ci95_lower=diff.lower.item(),
                        ci95_upper=diff.upper.item(),
                    )
                )
    return summary, curves, pairs


def plot(curves, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, scenario in zip(axes, COSTS, strict=True):
        for method in METHODS:
            points = [r for r in curves if r["scenario"] == scenario and r["method"] == method]
            if points:
                x = [p["cost"] for p in points]
                ax.step(x, [p["median"] for p in points], where="post", label=LABELS[method])
                ax.fill_between(
                    x,
                    [p["p25"] for p in points],
                    [p["p75"] for p in points],
                    step="post",
                    alpha=0.14,
                )
        ax.set(
            title=TITLES[scenario],
            xlabel="Cumulative cost units",
            ylabel="Confirmed hypervolume gap",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(output, dpi=125)
    plt.close(fig)


def read_results(campaign, catalog):
    """Validate a saved campaign and recompute its tables against a measured catalog."""
    manifest = json.loads((campaign / "manifest.json").read_text(encoding="utf-8"))
    schema = dict(
        source=list(SOURCES["titanium"]),
        candidates=len(catalog.features),
        methods=list(METHODS),
        costs={s: list(c) for s, c in COSTS.items()},
        full_equivalents=FULL_EQUIVALENTS,
        initial=INITIAL,
        epig_noise_variance=NOISE,
    )
    if any(manifest.get(k) != value for k, value in schema.items()):
        raise ValueError("Manifest differs from the measurement protocol.")
    seeds = manifest["seeds"]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int or s < 0 for s in seeds)
    ):
        raise ValueError("Invalid seed list.")
    expected = {
        (scenario, method, seed) for scenario in COSTS for method in METHODS for seed in seeds
    }
    records = {}
    y = normalized_targets("titanium", catalog.observed)
    with (campaign / "trials.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["scenario"], row["method"], row["seed"]
            if key not in expected or key in records:
                raise ValueError("Unexpected or duplicate trial.")
            records[key] = verify(row, catalog, y)
    if expected != records.keys():
        raise ValueError("Missing trials.")
    return aggregate(records, seeds)


def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    catalog = load_catalog("titanium", args.data_dir)
    summary, curves, pairs = read_results(args.campaign, catalog)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("summary", summary), ("curves", curves), ("paired", pairs)):
        if rows:
            write_csv(args.output / f"{name}.csv", list(rows[0]), rows)
    plot(curves, args.output / "cost-curves.png")


if __name__ == "__main__":
    main()
