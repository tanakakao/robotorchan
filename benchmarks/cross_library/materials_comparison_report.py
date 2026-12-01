"""Verify and summarize the composition and process optimization campaign."""

import argparse
import json
from math import isfinite
from pathlib import Path

import matplotlib
import torch
from advanced_bo_comparison_report import distribution
from botorch.utils.multi_objective.pareto import is_non_dominated
from comparison_summary import write_csv
from materials_comparison import indicator, load_catalog, normalized_targets

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TITLES = {"supercon": "Superconductor composition", "titanium": "Ti alloy LPBF process"}
METRICS = {
    "supercon": "Catalog temperature gap (K)",
    "titanium": "Catalog normalized hypervolume gap",
}
LABELS = {
    "random": "Random",
    "ei": "robotorchan EI",
    "botorch_ei": "BoTorch EI",
    "ucb": "robotorchan UCB",
    "thompson": "robotorchan Thompson",
    "weighted_ei": "robotorchan weighted EI",
    "ehvi": "robotorchan qLogEHVI",
    "botorch_ehvi": "BoTorch qLogEHVI",
}


def trace(row, catalog, manifest):
    case = row["case"]
    initial, budget = manifest["initial"], manifest["budget"]
    history = row["history"]
    ids = [point["id"] for point in history]
    if (
        len(ids) > budget
        or len(set(ids)) != len(ids)
        or any(type(i) is not int or i < 0 or i >= len(catalog.features) for i in ids)
    ):
        raise ValueError("Invalid candidate ID or evaluation budget.")
    generator = torch.Generator().manual_seed(row["seed"])
    expected = torch.randperm(len(catalog.features), generator=generator)[:initial].tolist()
    if ids[:initial] != expected[: len(ids)]:
        raise ValueError("Initial candidates differ from the common seed design.")
    if row["status"] == "ok" and len(ids) != budget:
        raise ValueError("A completed trial has an incomplete budget.")
    if row["status"] == "error" and not row.get("error"):
        raise ValueError("A failed trial lacks an error record.")
    for n, (point, i) in enumerate(zip(history, ids, strict=True)):
        elapsed = point["proposal_seconds"]
        if (
            tuple(point["source_rows"]) != catalog.source_rows[i]
            or point["outcomes"] != catalog.observed[i].tolist()
            or (n < initial and elapsed is not None)
            or (n >= initial and (elapsed is None or not isfinite(elapsed) or elapsed < 0))
        ):
            raise ValueError("Evaluation log differs from the source or protocol.")
    y = normalized_targets(case, catalog.observed)
    optimum = manifest["cases"][case]["best"]
    if len(y) != manifest["cases"][case]["candidate_count"] or optimum != indicator(case, y):
        raise ValueError("Source pool differs from the manifest.")
    return [optimum - indicator(case, y[ids[:n]]) for n in range(initial, len(ids) + 1)]


def load(campaign, data):
    manifest = json.loads((campaign / "manifest.json").read_text())
    catalogs = {case: load_catalog(case, data) for case in manifest["cases"]}
    results = {}
    for case, catalog in catalogs.items():
        remaining = {(case, m, s) for m in manifest["methods"][case] for s in manifest["seeds"]}
        with (campaign / f"{case}.jsonl").open() as file:
            for line in file:
                row = json.loads(line)
                key = (row["case"], row["method"], row["seed"])
                if key not in remaining or row["status"] not in {"ok", "error"}:
                    raise ValueError(f"Unexpected outcome {key}.")
                remaining.remove(key)
                results[key] = row, trace(row, catalog, manifest)
        if remaining:
            raise ValueError(f"Missing records for {case}.")
    return manifest, catalogs, results


def summarize(manifest, catalogs, results):
    summary, paired, curves = [], [], []
    for case, catalog in catalogs.items():
        methods = manifest["methods"][case]
        finals = {}
        for method in methods:
            cohort = {s: results[case, method, s] for s in manifest["seeds"]}
            completed = {s: row for s, row in cohort.items() if row[0]["status"] == "ok"}
            finals[method] = {s: curve[-1] for s, (_, curve) in completed.items()}
            metrics = {
                "final_gap": list(finals[method].values()),
                "found_catalog_optimum": [float(abs(v) < 1e-12) for v in finals[method].values()],
                "proposal_seconds": [
                    sum(p["proposal_seconds"] for p in row["history"][manifest["initial"] :])
                    for row, _ in completed.values()
                ],
            }
            if case == "titanium":
                normalized = normalized_targets(case, catalog.observed)
                pareto = is_non_dominated(normalized).nonzero(as_tuple=True)[0].tolist()
                metrics["catalog_pareto_points_found"] = [
                    float(sum(p["id"] in pareto for p in row["history"]))
                    for row, _ in completed.values()
                ]
            for name, values in metrics.items():
                summary.append(
                    dict(
                        case=case,
                        method=method,
                        metric=name,
                        planned=len(cohort),
                        completed=len(completed),
                        **distribution(values),
                    )
                )
            for n in range(manifest["initial"], manifest["budget"] + 1):
                values = [c[n - manifest["initial"]] for _, c in completed.values()]
                curves.append(
                    dict(
                        case=case,
                        method=method,
                        evaluations=n,
                        seeds=len(values),
                        **distribution(values),
                    )
                )
        contrasts = [(m, "random") for m in methods if m != "random"]
        if case == "titanium":
            contrasts.extend([("ehvi", "botorch_ehvi"), ("ehvi", "weighted_ei")])
        else:
            contrasts.extend([(m, "ei") for m in ("botorch_ei", "ucb", "thompson")])
        for method, reference in contrasts:
            lhs, rhs = finals[method], finals[reference]
            seeds = sorted(lhs.keys() & rhs.keys())
            if len(seeds) < 2:
                continue
            samples = [
                {s: torch.tensor([values[s]], dtype=torch.double) for s in seeds}
                for values in (lhs, rhs)
            ]
            diff = compare_paired_bootstrap(*samples, n_resamples=10_000).difference
            paired.append(
                dict(
                    case=case,
                    method=method,
                    reference=reference,
                    seed_pairs=len(seeds),
                    mean_difference=diff.mean.item(),
                    ci95_lower=diff.lower.item(),
                    ci95_upper=diff.upper.item(),
                )
            )
    return summary, paired, curves


def plot(manifest, catalogs, results, curves, output):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    for ax, (case, methods) in zip(axes[:2], manifest["methods"].items(), strict=True):
        for method in methods:
            data = [r for r in curves if r["case"] == case and r["method"] == method and r["seeds"]]
            if not data:
                continue
            x = [r["evaluations"] for r in data]
            (line,) = ax.plot(x, [r["median"] for r in data], label=LABELS[method])
            ax.fill_between(
                x,
                [r["p25"] for r in data],
                [r["p75"] for r in data],
                color=line.get_color(),
                alpha=0.10,
            )
        ax.set(title=TITLES[case], xlabel="Paid evaluations", ylabel=METRICS[case])
        ax.legend(fontsize=8)

    catalog = catalogs["titanium"].observed
    front = is_non_dominated(normalized_targets("titanium", catalog))
    axes[2].scatter(catalog[:, 1], catalog[:, 0], color="0.75", label="Catalog", s=18)
    axes[2].scatter(
        catalog[front, 1],
        catalog[front, 0],
        facecolors="none",
        edgecolors="0.3",
        label="Catalog Pareto set",
        s=60,
    )
    seed = manifest["seeds"][0]
    for method, marker in (("random", "x"), ("ehvi", "+")):
        row, _ = results["titanium", method, seed]
        selected = [p["id"] for p in row["history"]]
        axes[2].scatter(
            catalog[selected, 1],
            catalog[selected, 0],
            marker=marker,
            label=LABELS[method],
            s=40,
        )
    axes[2].set(
        title=f"Evaluated settings, seed {seed}",
        xlabel="Mean surface roughness (µm)",
        ylabel="Ultimate tensile strength (MPa)",
    )
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(output / "learning-curves.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest, catalogs, results = load(args.campaign, args.data_dir)
    summary, paired, curves = summarize(manifest, catalogs, results)
    args.output.mkdir(parents=True, exist_ok=False)
    base, stats = ("case", "method"), ("mean", "sd", "p25", "median", "p75")
    write_csv(
        args.output / "summary.csv", (*base, "metric", "planned", "completed", *stats), summary
    )
    write_csv(args.output / "curves.csv", (*base, "evaluations", "seeds", *stats), curves)
    write_csv(
        args.output / "paired.csv",
        (*base, "reference", "seed_pairs", "mean_difference", "ci95_lower", "ci95_upper"),
        paired,
    )
    plot(manifest, catalogs, results, curves, args.output)


if __name__ == "__main__":
    main()
