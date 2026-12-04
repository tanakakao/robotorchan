"""Validate Phase 7 replay records and summarize paid-label learning curves."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from math import isfinite
from pathlib import Path

import torch

from robotorchan.benchmarks.multiseed_statistics import compare_paired_bootstrap

from ..advanced_bo.advanced_bo_comparison_report import distribution
from ..common.comparison_summary import write_csv
from .active_learning_comparison import design, targets

PRIMARY = {
    "regression": ("rmse", 0.30),
    "binary": ("brier", 0.18),
    "multiclass": ("log_loss", 0.80),
    "ordinal": ("ranked_probability_score", 0.14),
    "level_set": ("level_set_error", 0.10),
    "binary_label_noise": ("brier", 0.18),
    "binary_input_uncertainty": ("brier", 0.18),
}


def validate_history(row, manifest, shared_design):
    initial, budget = manifest["initial"], manifest["additional_labels"]
    history, q = row["history"], row["q"]
    x, _, pool, pool_y, _, _, signature = shared_design
    if row.get("design_sha256") != signature:
        raise ValueError("Trial does not use the expected initial data, pool and test set.")
    if [p["labels"] for p in history] != list(range(initial, initial + budget + 1, q)):
        raise ValueError("Trial does not meet its paid-label budget.")
    seen = set()
    continuous = row["policy"].startswith("continuous_")
    primary, _ = PRIMARY[row["scenario"]]
    for point in history:
        metrics = point["metrics"]
        if primary not in metrics or not all(isfinite(v) for v in metrics.values()):
            raise ValueError("Missing or nonfinite predictive scores.")
        if not isfinite(point["fit_seconds"]) or point["fit_seconds"] < 0:
            raise ValueError("Invalid model fit time.")
    for point in history[:-1]:
        if not isfinite(point["proposal_seconds"]) or point["proposal_seconds"] < 0:
            raise ValueError("Invalid proposal time.")
        query = torch.tensor(point["candidate"], dtype=x.dtype)
        if query.shape != (q, x.shape[1]) or not ((query >= 0) & (query <= 1)).all():
            raise ValueError("Invalid proposed coordinates.")
        if continuous:
            if torch.cdist(query, x).min() < 1e-6:
                raise ValueError("Continuous trial repeated a candidate.")
            if point["observation"] != targets(row["scenario"], query).tolist():
                raise ValueError("Continuous observation does not match the shared oracle.")
            x = torch.cat((x, query))
        else:
            ids = point["pool_indices"]
            if (
                len(ids) != q
                or len(set(ids)) != q
                or any(i < 0 or i >= len(pool) or i in seen for i in ids)
            ):
                raise ValueError("Pool trial repeated or exceeded the candidate set.")
            seen.update(ids)
            if not torch.equal(query, pool[ids]) or point["observation"] != pool_y[ids].tolist():
                raise ValueError("A pool observation does not match the shared oracle.")
    calibration = row.get("calibration_bins", {})
    scenario = row["scenario"]
    if scenario.startswith("binary"):
        expected_events = {"positive"}
    elif scenario == "ordinal":
        expected_events = {"at_most_0", "at_most_1"}
    elif scenario == "multiclass":
        expected_events = {"top_label"}
    else:
        expected_events = set()
    if calibration.keys() != expected_events:
        raise ValueError("Missing or unexpected calibration events.")
    for bins in calibration.values():
        if (
            len(bins) != 10
            or sum(b[0] for b in bins) != manifest["test"]
            or any(
                not 0 <= probability <= count or not 0 <= observed <= count
                for count, probability, observed in bins
            )
        ):
            raise ValueError("Invalid calibration bin counts.")


def load(campaign):
    manifest = json.loads((campaign / "manifest.json").read_text())
    rows = {}
    for scenario, cells in manifest["cells"].items():
        expected = {
            (scenario, policy, q, seed) for policy, q in cells for seed in manifest["seeds"]
        }
        seen, shared = set(), {}
        with (campaign / f"{scenario}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                seed = row["seed"]
                key = (row["scenario"], row["policy"], row["q"], seed)
                if key not in expected or key in seen or row["status"] not in ("ok", "error"):
                    raise ValueError(f"Invalid trial {key}.")
                if row["status"] == "ok":
                    if seed not in shared:
                        shared[seed] = design(scenario, seed)
                    validate_history(row, manifest, shared[seed])
                elif not row.get("error_type") or not row.get("error"):
                    raise ValueError(f"Missing error details for {key}.")
                rows[key] = row
                seen.add(key)
        if seen != expected:
            raise ValueError(f"Incomplete result grid for {scenario}.")
    return manifest, rows


def combine(primary, specialist):
    manifest, rows = load(primary)
    if specialist is None:
        return manifest, rows
    extra, extra_rows = load(specialist)
    shared_fields = ("seeds", "initial", "additional_labels", "pool", "test", "lock_sha256")
    if any(manifest[field] != extra[field] for field in shared_fields) or rows.keys() & extra_rows:
        raise ValueError("Primary and specialist campaigns must use one nonoverlapping protocol.")
    for scenario, cells in extra["cells"].items():
        manifest["cells"][scenario].extend(cells)
    return manifest, {**rows, **extra_rows}


def final_metrics(row):
    metric, threshold = PRIMARY[row["scenario"]]
    history = row["history"]
    common = [point["metrics"][metric] for point in history if point["labels"] % 2 == 0]
    # Normalized trapezoidal area over shared paid-label checkpoints.
    aulc = sum((a + b) / 2 for a, b in pairwise(common)) / (len(common) - 1)
    first = next((p["labels"] for p in history if p["metrics"][metric] <= threshold), None)
    return {
        **history[-1]["metrics"],
        "primary_aulc": aulc,
        "threshold_reached": float(first is not None),
        "labels_to_threshold": first,
        "fit_seconds": sum(p["fit_seconds"] for p in history),
        "proposal_seconds": sum(p["proposal_seconds"] for p in history[:-1]),
        "continuous_fallbacks": sum(p.get("fallback", False) for p in history[:-1]),
    }


def comparisons(scenario, cells):
    reference = ("random", 1)
    pairs = [(cell, reference) for cell in cells if cell != reference]
    for active, external in (
        ("entropy", "sklearn_entropy"),
        ("variance", "sklearn_variance"),
        ("straddle", "sklearn_straddle"),
    ):
        if (active, 1) in cells:
            pairs.append(((active, 1), (external, 1)))
        if (active, 2) in cells:
            pairs.append(((active, 2), (active, 1)))
    if ("specialist_entropy", 1) in cells:
        pairs.extend(
            [
                (("specialist_entropy", 1), ("specialist_random", 1)),
                (("entropy", 1), ("specialist_entropy", 1)),
            ]
        )
    if scenario == "binary":
        pairs.append((("joint_bald", 2), ("entropy", 2)))
    if scenario == "level_set":
        pairs.extend(
            [
                (("continuous_straddle", 1), ("continuous_random", 1)),
                (("continuous_straddle", 1), ("straddle", 1)),
            ]
        )
    return pairs


def paired_rows(scenario, cells, finals):
    primary, _ = PRIMARY[scenario]
    metrics = (primary, "primary_aulc", "threshold_reached", "fit_seconds", "proposal_seconds")
    for cell, reference in comparisons(scenario, cells):
        left, right = finals[cell], finals[reference]
        common = sorted(left.keys() & right.keys())
        if len(common) < 2:
            continue

        def series(results, seeds):
            return {
                seed: torch.tensor(
                    [results[seed][metric] for metric in metrics], dtype=torch.double
                )
                for seed in seeds
            }

        delta = compare_paired_bootstrap(
            series(left, common), series(right, common), n_resamples=10_000
        ).difference
        for idx, metric in enumerate(metrics):
            yield dict(
                scenario=scenario,
                policy=cell[0],
                q=cell[1],
                reference=reference[0],
                reference_q=reference[1],
                metric=metric,
                paired_seeds=len(common),
                mean_difference=delta.mean[idx].item(),
                ci95_lower=delta.lower[idx].item(),
                ci95_upper=delta.upper[idx].item(),
            )


def summarize(manifest, rows):
    summary, curves, paired, calibration = [], [], [], []
    for scenario, manifest_cells in manifest["cells"].items():
        cells = [tuple(cell) for cell in manifest_cells]
        finals = {}
        for policy, q in cells:
            meta = dict(scenario=scenario, policy=policy, q=q)
            cases = {seed: rows[scenario, policy, q, seed] for seed in manifest["seeds"]}
            successful = {seed: row for seed, row in cases.items() if row["status"] == "ok"}
            final = {seed: final_metrics(row) for seed, row in successful.items()}
            finals[policy, q] = final
            metrics = sorted({metric for result in final.values() for metric in result})
            summary.append(
                dict(
                    **meta,
                    metric="trial_success",
                    planned=len(cases),
                    completed=len(successful),
                    values=len(cases),
                    **distribution([float(row["status"] == "ok") for row in cases.values()]),
                )
            )
            for metric in metrics:
                values = [
                    result[metric] for result in final.values() if result.get(metric) is not None
                ]
                summary.append(
                    dict(
                        **meta,
                        metric=metric,
                        planned=len(cases),
                        completed=len(successful),
                        values=len(values),
                        **distribution(values),
                    )
                )
            checkpoints = defaultdict(list)
            event_bins = defaultdict(lambda: [0, 0.0, 0])
            for row in successful.values():
                for point in row["history"]:
                    for metric, value in point["metrics"].items():
                        checkpoints[point["labels"], metric].append(value)
                for event, bins in row.get("calibration_bins", {}).items():
                    for idx, (count, probability, outcomes) in enumerate(bins):
                        vector = event_bins[event, idx]
                        vector[0] += count
                        vector[1] += probability
                        vector[2] += outcomes
            for (labels, metric), values in sorted(checkpoints.items()):
                curves.append(
                    dict(
                        **meta,
                        labels=labels,
                        metric=metric,
                        seeds=len(values),
                        **distribution(values),
                    )
                )
            for (event, idx), (n, probability, outcomes) in sorted(event_bins.items()):
                calibration.append(
                    dict(
                        **meta,
                        event=event,
                        bin_lower=idx / 10,
                        bin_upper=(idx + 1) / 10,
                        test_predictions=n,
                        mean_probability=probability / n if n else None,
                        observed_frequency=outcomes / n if n else None,
                    )
                )
        paired.extend(paired_rows(scenario, cells, finals))
    return summary, curves, paired, calibration


def draw_curves(curves, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
    for ax, (scenario, (metric, _)) in zip(axes.flat, PRIMARY.items(), strict=False):
        relevant = [r for r in curves if r["scenario"] == scenario and r["metric"] == metric]
        groups = defaultdict(list)
        for row in relevant:
            groups[row["policy"], row["q"]].append(row)
        for (policy, q), group in groups.items():
            labels = [p["labels"] for p in group]
            (line,) = ax.plot(
                labels, [p["median"] for p in group], label=f"{policy} q={q}", marker="."
            )
            ax.fill_between(
                labels,
                [p["p25"] for p in group],
                [p["p75"] for p in group],
                color=line.get_color(),
                alpha=0.10,
            )
        ax.set(title=scenario.replace("_", " ").capitalize(), xlabel="Paid labels", ylabel=metric)
        ax.grid(alpha=0.2)
        if groups:
            ax.legend(fontsize=7)
    axes.flat[-1].set_visible(False)
    fig.savefig(output / "learning-curves.png", dpi=140)
    plt.close(fig)


def draw_calibration(calibration, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    events = (
        ("binary", "positive"),
        ("multiclass", "top_label"),
        ("ordinal", "at_most_0"),
        ("ordinal", "at_most_1"),
        ("binary_label_noise", "positive"),
        ("binary_input_uncertainty", "positive"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for ax, (scenario, event) in zip(axes.flat, events, strict=True):
        ax.plot([0, 1], [0, 1], linestyle="--", color="0.65")
        for policy in ("random", "entropy", "sklearn_entropy", "specialist_entropy"):
            bins = [
                row
                for row in calibration
                if (row["scenario"], row["event"], row["policy"], row["q"])
                == (scenario, event, policy, 1)
                and row["test_predictions"] > 0
            ]
            if bins:
                ax.plot(
                    [row["mean_probability"] for row in bins],
                    [row["observed_frequency"] for row in bins],
                    marker=".",
                    label=policy,
                )
        ax.set(
            title=f"{scenario.replace('_', ' ').capitalize()} ({event.replace('_', ' ')})",
            xlabel="Mean probability",
            ylabel="Observed frequency",
            xlim=(0, 1),
            ylim=(0, 1),
            aspect="equal",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "calibration.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--specialist", type=Path, help="Matching scikit-activeml campaign.")
    args = parser.parse_args()
    summary, curves, paired, calibration = summarize(*combine(args.campaign, args.specialist))
    args.output.mkdir(parents=True, exist_ok=False)
    distribution_fields = ("mean", "sd", "p25", "median", "p75")
    names = ("scenario", "policy", "q")
    write_csv(
        args.output / "summary.csv",
        (*names, "metric", "planned", "completed", "values", *distribution_fields),
        summary,
    )
    write_csv(
        args.output / "curves.csv",
        (*names, "labels", "metric", "seeds", *distribution_fields),
        curves,
    )
    write_csv(
        args.output / "paired.csv",
        (
            *names,
            "reference",
            "reference_q",
            "metric",
            "paired_seeds",
            "mean_difference",
            "ci95_lower",
            "ci95_upper",
        ),
        paired,
    )
    write_csv(
        args.output / "calibration.csv",
        (
            *names,
            "event",
            "bin_lower",
            "bin_upper",
            "test_predictions",
            "mean_probability",
            "observed_frequency",
        ),
        calibration,
    )
    draw_curves(curves, args.output)
    draw_calibration(calibration, args.output)


if __name__ == "__main__":
    main()
