"""Validate and summarize the four final Phase 6 campaigns."""

import argparse
import json
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import stdev

import torch

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

from ..common.comparison_summary import write_csv

METRICS = {
    "causal": ("simple_regret", "cumulative_cost", "near_optimal", "runtime_seconds"),
    "decoupled": ("hypervolume", "runtime_seconds"),
    "robust": ("deployment_regret", "nominal_score", "runtime_seconds"),
    "lookahead": ("regret", "proposal_seconds", "runtime_seconds"),
}
CONTROLS = {
    "causal": "gp_bo",
    "decoupled": "coupled_sobol",
    "robust": "nominal_qsr",
    "lookahead": "logei",
}
AXES = {
    "causal": "evaluation",
    "decoupled": "cost",
    "robust": "evaluations",
    "lookahead": "evaluations",
}


def validate_history(row, manifest):
    scenario, method, history = row["scenario"], row["method"], row["history"]
    config = manifest[scenario]
    axis = AXES[scenario]
    checkpoints = [point[axis] for point in history]
    if scenario == "decoupled":
        initial, budget, costs = config["initial_cost"], config["budget"], config["output_costs"]
        observations = history[0]["observations"]
        n_initial = initial // sum(costs)
        if checkpoints[0] != initial or checkpoints[-1] != budget:
            raise ValueError("Decoupled cost endpoints differ from the protocol.")
        if observations != [n_initial] * len(costs):
            raise ValueError("Decoupled initial output counts differ from the protocol.")
        for point, prior in zip(history[1:], history[:-1], strict=True):
            increments = [
                n - p for n, p in zip(point["observations"], prior["observations"], strict=True)
            ]
            charge = sum(n * c for n, c in zip(increments, costs, strict=True))
            if (
                any(n not in (0, 1) for n in increments)
                or charge <= 0
                or charge != point[axis] - prior[axis]
                or (method.startswith("coupled_") and not all(increments))
            ):
                raise ValueError("Invalid decoupled cost ledger or output counts.")
        return (history[0]["hypervolume"], tuple(observations))

    if scenario == "causal":
        initial = 3 * config["initial_per_set"]
        if checkpoints != list(range(1, initial + config["steps"] + 1)):
            raise ValueError("Causal evaluation budget differs from the protocol.")
        best, cumulative = -float("inf"), 0.0
        costs = {("X",): 1.0, ("Z",): 1.5, ("X", "Z"): 3.0}
        for point in history:
            nodes = tuple(sorted(point["intervention_nodes"]))
            cost = costs.get(nodes)
            best = max(best, point["outcome_truth"])
            cumulative += point["evaluation_cost"]
            is_initial = point[axis] <= initial
            if (
                point["evaluation_cost"] != cost
                or point["cumulative_cost"] != cumulative
                or point["is_initial"] != is_initial
                or (method == "gp_bo" and not is_initial and nodes != ("X", "Z"))
                or point["best_truth"] != best
                or point["simple_regret"] != max(0.0, -best)
            ):
                raise ValueError("Invalid causal intervention ledger or incumbent.")
        return json.dumps(history[:initial], sort_keys=True)

    initial = config["initial"]
    if checkpoints != list(range(initial, initial + config["steps"] + 1)):
        raise ValueError(f"Incorrect evaluation budget for {scenario}.")
    if scenario == "lookahead":
        for point, prior in zip(history[1:], history[:-1], strict=True):
            expected = min(prior["regret"], point["objective"] - row["optimum"])
            if not isclose(point["regret"], expected, abs_tol=1e-12):
                raise ValueError("Incorrect lookahead incumbent.")
    return row["initial_sha256"]


def load(campaign):
    manifest = json.loads((campaign / "manifest.json").read_text())
    expected = {
        (scenario, method, seed)
        for scenario, methods in manifest["cells"].items()
        for method in methods
        for seed in manifest["seeds"]
    }
    rows, signatures = {}, defaultdict(set)
    with (campaign / "results.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            scenario, _method, seed = key = row["scenario"], row["method"], row["seed"]
            if key not in expected or key in rows or row["status"] not in ("ok", "error"):
                raise ValueError(f"Invalid trial {key}.")
            if not isfinite(row["runtime_seconds"]) or row["runtime_seconds"] < 0:
                raise ValueError(f"Invalid wall time for {key}.")
            rows[key] = row
            if row["status"] == "error":
                if not row.get("error_type") or "error" not in row:
                    raise ValueError(f"Missing failure details for {key}.")
                continue
            if not row["history"] or not all(
                isfinite(point[METRICS[scenario][0]]) for point in row["history"]
            ):
                raise ValueError(f"Empty history or invalid primary metric for {key}.")
            signatures[scenario, seed].add(validate_history(row, manifest))
    if set(rows) != expected or any(len(values) != 1 for values in signatures.values()):
        raise ValueError("Incomplete trial grid or mismatched initial observations.")
    return manifest, rows


def final_metrics(row, config):
    history = row["history"]
    result = {**history[-1], "runtime_seconds": row["runtime_seconds"]}
    if row["scenario"] == "causal":
        result["near_optimal"] = float(result["simple_regret"] <= config["near_optimal_threshold"])
    elif row["scenario"] == "lookahead":
        result["proposal_seconds"] = sum(p["propose_seconds"] for p in history[1:])
    return result


def distribution(values):
    if not values:
        return dict(mean=None, sd=None, p25=None, median=None, p75=None)
    data = torch.tensor(values, dtype=torch.double)
    if not data.isfinite().all():
        raise ValueError("Nonfinite metric.")
    lo, median, hi = torch.quantile(data, data.new_tensor([0.25, 0.5, 0.75])).tolist()
    return dict(
        mean=data.mean().item(),
        sd=stdev(values) if len(values) > 1 else None,
        p25=lo,
        median=median,
        p75=hi,
    )


def compare(manifest, rows, output):
    summaries, pairs, curves = [], [], []
    for scenario, methods in manifest["cells"].items():
        config = manifest[scenario]
        control = CONTROLS[scenario]
        metric = METRICS[scenario][0]
        axis = AXES[scenario]
        finals = {method: {} for method in methods}
        for method in methods:
            checkpoints = defaultdict(list)
            for seed in manifest["seeds"]:
                row = rows[scenario, method, seed]
                if row["status"] != "ok":
                    continue
                finals[method][seed] = final_metrics(row, config)
                history = row["history"]
                if scenario == "decoupled":
                    # At a budget between charges, use only the last affordable checkpoint.
                    position = 0
                    for cost in range(config["initial_cost"], config["budget"] + 1):
                        while position + 1 < len(history) and history[position + 1][axis] <= cost:
                            position += 1
                        checkpoints[cost].append(history[position][metric])
                else:
                    for point in history:
                        checkpoints[point[axis]].append(point[metric])
            metadata = dict(scenario=scenario, method=method)
            completed = len(finals[method])
            for name in METRICS[scenario]:
                values = [result[name] for result in finals[method].values()]
                summaries.append(
                    dict(
                        **metadata,
                        metric=name,
                        planned=len(manifest["seeds"]),
                        completed=completed,
                        failed=len(manifest["seeds"]) - completed,
                        **distribution(values),
                    )
                )
            for checkpoint, values in sorted(checkpoints.items()):
                curves.append(
                    dict(
                        **metadata,
                        metric=metric,
                        axis=axis,
                        checkpoint=checkpoint,
                        seeds=len(values),
                        **distribution(values),
                    )
                )
        comparisons = [(method, control) for method in methods if method != control]
        if scenario == "decoupled":
            comparisons.extend(
                [
                    ("decoupled_epig", "coupled_epig"),
                    ("decoupled_epig", "decoupled_sobol"),
                ]
            )
        for method, reference in comparisons:
            common = sorted(finals[method].keys() & finals[reference].keys())
            names = METRICS[scenario]
            if len(common) < 2:
                continue
            contrast = compare_paired_bootstrap(
                {
                    seed: torch.tensor(
                        [finals[method][seed][name] for name in names], dtype=torch.double
                    )
                    for seed in common
                },
                {
                    seed: torch.tensor(
                        [finals[reference][seed][name] for name in names], dtype=torch.double
                    )
                    for seed in common
                },
                n_resamples=10_000,
            ).difference
            for i, name in enumerate(names):
                pairs.append(
                    dict(
                        scenario=scenario,
                        method=method,
                        reference=reference,
                        metric=name,
                        paired_seeds=len(common),
                        mean_difference=contrast.mean[i].item(),
                        ci95_lower=contrast.lower[i].item(),
                        ci95_upper=contrast.upper[i].item(),
                    )
                )

    summary_fields = ("mean", "sd", "p25", "median", "p75")
    output.mkdir(parents=True, exist_ok=False)
    write_csv(
        output / "summary.csv",
        (
            "scenario",
            "method",
            "metric",
            "planned",
            "completed",
            "failed",
            *summary_fields,
        ),
        summaries,
    )
    write_csv(
        output / "paired.csv",
        (
            "scenario",
            "method",
            "reference",
            "metric",
            "paired_seeds",
            "mean_difference",
            "ci95_lower",
            "ci95_upper",
        ),
        pairs,
    )
    write_csv(
        output / "curves.csv",
        (
            "scenario",
            "method",
            "metric",
            "axis",
            "checkpoint",
            "seeds",
            *summary_fields,
        ),
        curves,
    )

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    titles = {
        "causal": ("Causal BO", "Intervention evaluations", "Simple regret"),
        "decoupled": ("Decoupled BO", "Available cumulative budget", "Recommendation hypervolume"),
        "robust": ("Input-robust BO", "Nominal evaluations", "Deployment regret"),
        "lookahead": ("Lookahead BO", "Objective evaluations", "Simple regret"),
    }
    for ax, (scenario, methods) in zip(axes.flat, manifest["cells"].items(), strict=True):
        title, xlabel, ylabel = titles[scenario]
        for method in methods:
            data = [r for r in curves if r["scenario"] == scenario and r["method"] == method]
            if not data:
                continue
            checkpoints = [r["checkpoint"] for r in data]
            (line,) = ax.plot(checkpoints, [r["median"] for r in data], marker=".", label=method)
            ax.fill_between(
                checkpoints,
                [r["p25"] for r in data],
                [r["p75"] for r in data],
                color=line.get_color(),
                alpha=0.12,
            )
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.2)
        if ax.lines:
            ax.legend(fontsize=8)
    figure.savefig(output / "curves.png", dpi=150)
    plt.close(figure)


def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(*load(args.campaign), args.output)


if __name__ == "__main__":
    main()
