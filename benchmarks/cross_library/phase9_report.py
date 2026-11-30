"""Validate Phase 9 candidate histories and summarize paired offline comparisons."""

import argparse
import json
from itertools import pairwise
from math import isfinite
from pathlib import Path
from statistics import mean

import matplotlib
import torch
from phase5_summary import write_csv
from phase6_remaining_report import distribution
from phase9 import load_pool

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGET_GAP = {"concrete": 5.0, "energy": 1.0}
LABELS = {
    "random": "Random",
    "botorch": "BoTorch GP",
    "robotorchan": "robotorchan GP",
    "sklearn": "scikit-learn GP",
}


def verify(row, pool, manifest):
    history = row["history"]
    initial, budget = manifest["initial"], manifest["budget"]
    if row["status"] == "ok" and len(history) != budget:
        raise ValueError("Completed trial has a mismatched evaluation budget.")
    if row["status"] == "error" and (not row.get("error_type") or "error" not in row):
        raise ValueError("Failed trial must record the reason.")
    ids = [point["id"] for point in history]
    if (
        len(ids) > budget
        or len(set(ids)) != len(ids)
        or any(i < 0 or i >= len(pool.x) for i in ids)
    ):
        raise ValueError("Invalid or repeated candidate ID.")
    generator = torch.Generator().manual_seed(row["seed"])
    initial_ids = torch.randperm(len(pool.x), generator=generator)[:initial].tolist()
    prefix = min(len(ids), initial)
    if ids[:prefix] != initial_ids[:prefix]:
        raise ValueError("Trial differs from the shared initial design.")

    best = None
    for step, (i, point) in enumerate(zip(ids, history, strict=True)):
        values = pool.y[i]
        feasible = bool(pool.feasible(values))
        if step < initial:
            policy = "initial"
        elif row["method"] == "random":
            policy = "random"
        else:
            policy = "feasibility" if best is None else "improvement"
        if feasible:
            best = values[0].item() if best is None else max(best, values[0].item())
        seconds = point["proposal_seconds"]
        if (
            tuple(point["source_rows"]) != pool.source_rows[i]
            or point["objective"] != pool.objective_sign * values[0].item()
            or point["heating"] != (values[1].item() if pool.cap is not None else None)
            or point["feasible"] != feasible
            or point["best_feasible"] != (pool.objective_sign * best if best is not None else None)
            or point["policy"] != policy
            or (step < initial and seconds is not None)
            or (step >= initial and (seconds is None or not isfinite(seconds) or seconds < 0))
        ):
            raise ValueError(
                "Recorded data, cost, feasibility or incumbent differs from the oracle."
            )


def load(campaign, data):
    manifest = json.loads((campaign / "manifest.json").read_text())
    rows = {}
    for case, spec in manifest["cases"].items():
        pool = load_pool(case, data)
        pool_best = pool.objective_sign * pool.y[pool.feasible(pool.y), 0].max().item()
        if (spec["pool_best"], spec["candidates"], spec["feasible_candidates"]) != (
            pool_best,
            len(pool.x),
            int(pool.feasible(pool.y).sum()),
        ):
            raise ValueError(f"Manifest does not match the {case} catalog.")
        expected = {
            (case, method, seed) for method in manifest["methods"] for seed in manifest["seeds"]
        }
        found = set()
        with (campaign / f"{case}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["case"], row["method"], row["seed"])
                if key not in expected or key in found or row["status"] not in ("ok", "error"):
                    raise ValueError(f"Unexpected trial {key}.")
                verify(row, pool, manifest)
                rows[key] = row
                found.add(key)
        if found != expected:
            raise ValueError(f"Incomplete trial grid for {case}.")
    return manifest, rows


def regret(point, spec):
    best = point["best_feasible"]
    return None if best is None else spec["objective_sign"] * (spec["pool_best"] - best)


def metrics(row, spec, initial, target_gap):
    history = row["history"]
    regrets = [regret(p, spec) for p in history]
    first_target = next(
        (i for i, r in enumerate(regrets, 1) if r is not None and r <= target_gap), None
    )
    initial_trace = regrets[initial - 1]
    online = history[initial:]
    online_regrets = regrets[initial - 1 :]
    area = None
    if all(value is not None for value in online_regrets):
        area = mean((a + b) / 2 for a, b in pairwise(online_regrets))
    return {
        "final_regret": regrets[-1],
        "initial_regret": initial_trace,
        "mean_budget_curve_regret": area,
        "first_target_evaluation": first_target,
        "target_reached": float(first_target is not None),
        "feasible_reached": float(regrets[-1] is not None),
        "online_infeasible_fraction": mean(not point["feasible"] for point in online),
        "proposal_seconds": sum(p["proposal_seconds"] for p in online),
    }


def summarize(manifest, rows):
    summaries, paired, curves = [], [], []
    initial, budget = manifest["initial"], manifest["budget"]
    for case, spec in manifest["cases"].items():
        finals = {}
        for method in manifest["methods"]:
            all_runs = {seed: rows[case, method, seed] for seed in manifest["seeds"]}
            completed = {seed: row for seed, row in all_runs.items() if row["status"] == "ok"}
            finals[method] = {
                seed: metrics(row, spec, initial, TARGET_GAP[case])
                for seed, row in completed.items()
            }
            meta = {"case": case, "method": method}
            names = sorted({name for result in finals[method].values() for name in result})
            values = [float(row["status"] == "ok") for row in all_runs.values()]
            summaries.append(
                dict(
                    **meta,
                    metric="success",
                    planned=len(all_runs),
                    completed=len(completed),
                    values=len(values),
                    **distribution(values),
                )
            )
            for name in names:
                values = [r[name] for r in finals[method].values() if r[name] is not None]
                summaries.append(
                    dict(
                        **meta,
                        metric=name,
                        planned=len(all_runs),
                        completed=len(completed),
                        values=len(values),
                        **distribution(values),
                    )
                )
            for n in range(initial, budget + 1):
                values = [regret(row["history"][n - 1], spec) for row in completed.values()]
                feasible = [value for value in values if value is not None]
                curves.append(
                    dict(
                        **meta,
                        evaluations=n,
                        completed=len(completed),
                        feasible=len(feasible),
                        **distribution(feasible),
                    )
                )

        pairs = [(m, "random") for m in manifest["methods"] if m != "random"]
        pairs.extend([("robotorchan", "botorch"), ("robotorchan", "sklearn")])
        for method, reference in pairs:
            first, second = finals[method], finals[reference]
            for name in ("final_regret", "target_reached", "online_infeasible_fraction"):
                common = [
                    seed
                    for seed in sorted(first.keys() & second.keys())
                    if first[seed][name] is not None and second[seed][name] is not None
                ]
                if len(common) < 2:
                    continue
                lhs = {s: torch.tensor([first[s][name]], dtype=torch.double) for s in common}
                rhs = {s: torch.tensor([second[s][name]], dtype=torch.double) for s in common}
                diff = compare_paired_bootstrap(lhs, rhs, n_resamples=10_000).difference
                paired.append(
                    dict(
                        case=case,
                        method=method,
                        reference=reference,
                        metric=name,
                        seed_pairs=len(common),
                        mean_difference=diff.mean.item(),
                        ci95_lower=diff.lower.item(),
                        ci95_upper=diff.upper.item(),
                    )
                )
    return summaries, paired, curves


def draw(curves, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for ax, case, title, unit in zip(
        axes,
        ("concrete", "energy"),
        ("28-day concrete strength", "Constrained cooling load"),
        ("MPa", "kWh/m²"),
        strict=False,
    ):
        for method, label in LABELS.items():
            group = [r for r in curves if r["case"] == case and r["method"] == method]
            valid = [r for r in group if r["feasible"]]
            if valid:
                x = [r["evaluations"] for r in valid]
                (line,) = ax.plot(x, [r["median"] for r in valid], label=label, marker=".")
                ax.fill_between(
                    x,
                    [r["p25"] for r in valid],
                    [r["p75"] for r in valid],
                    color=line.get_color(),
                    alpha=0.1,
                )
            if case == "energy" and any(r["completed"] for r in group):
                axes[2].plot(
                    [r["evaluations"] for r in group],
                    [100 * r["feasible"] / r["completed"] for r in group],
                    label=label,
                    marker=".",
                )
        ax.set(title=title, xlabel="Paid evaluations", ylabel=f"Pool regret ({unit})")
    axes[2].set(
        title="Building designs with a feasible incumbent",
        xlabel="Paid evaluations",
        ylabel="Completed seeds (%)",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.savefig(output / "learning-curves.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    summaries, paired, curves = summarize(*load(args.campaign, args.data_dir))
    args.output.mkdir(parents=True, exist_ok=False)
    base, stats = ("case", "method"), ("mean", "sd", "p25", "median", "p75")
    write_csv(
        args.output / "summary.csv",
        (*base, "metric", "planned", "completed", "values", *stats),
        summaries,
    )
    write_csv(
        args.output / "paired.csv",
        (*base, "reference", "metric", "seed_pairs", "mean_difference", "ci95_lower", "ci95_upper"),
        paired,
    )
    write_csv(
        args.output / "curves.csv", (*base, "evaluations", "completed", "feasible", *stats), curves
    )
    draw(curves, args.output)


if __name__ == "__main__":
    main()
