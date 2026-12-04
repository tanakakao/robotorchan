"""Estimate the concrete slump process window on a fixed recipe catalog."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from robotorchan.acquisition import qStraddle
from robotorchan.models import SingleTaskGP

from ..optimization.run import git_commit
from .real_data_comparison import MAXITER, SOURCES, load_pool, read_source

INITIAL, BUDGET = 6, 12
THRESHOLD = 0.8
WATER_TOLERANCE = 2.0
SEEDS = tuple(range(100, 110))
METHODS = ("random", "straddle")


def predict(model, x, bounds):
    with torch.no_grad():
        posterior = model.posterior(x, observation_noise=True)
        mean = posterior.mean.squeeze(-1)
        sd = posterior.variance.squeeze(-1).clamp_min(1e-12).sqrt()
        low, high = bounds
        probability = torch.special.ndtr((high - mean) / sd) - torch.special.ndtr((low - mean) / sd)
    return probability


def fit(x, slump):
    model = SingleTaskGP(x, slump.unsqueeze(-1))
    model.fit(optimizer_kwargs={"options": {"maxiter": MAXITER}})
    return model.eval()


def replay(job):
    x, slump, bounds, training, test, fold, seed = job
    torch.set_num_threads(1)
    x, slump = torch.from_numpy(x), torch.from_numpy(slump)
    rng = np.random.default_rng(seed)
    order = rng.permutation(training)
    rows = []
    with threadpool_limits(1):
        for method in METHODS:
            observed = order[:INITIAL].tolist()
            for step in range(INITIAL, BUDGET + 1):
                if method == "random" and step < BUDGET:
                    observed.append(int(order[step]))
                    continue
                torch.manual_seed(seed * 101 + step)
                model = fit(x[observed], slump[observed])
                if step == BUDGET:
                    p = predict(model, x[test], bounds)
                    rows.append(
                        dict(
                            method=method,
                            seed=seed,
                            fold=fold,
                            observed=observed,
                            test=test.tolist(),
                            probabilities=p.tolist(),
                        )
                    )
                else:
                    remaining = np.setdiff1d(training, observed)
                    candidates = x[remaining].unsqueeze(-2)
                    with torch.no_grad():
                        score = torch.stack(
                            [qStraddle(model, target=bound)(candidates) for bound in bounds]
                        ).amax(dim=0)
                    observed.append(int(remaining[score.argmax().item()]))
    return rows


def validate(rows, folds, seeds, size):
    expected = {(m, s, f) for m in METHODS for s in seeds for f in range(len(folds))}
    keys = set()
    for row in rows:
        _, seed, fold = key = row["method"], row["seed"], row["fold"]
        if key not in expected or key in keys:
            raise ValueError(f"Unexpected or repeated replay record: {key}.")
        training, test = folds[fold]
        initial = np.random.default_rng(seed).permutation(training)[:INITIAL].tolist()
        ids = row["observed"]
        p = np.asarray(row["probabilities"])
        if (
            len(ids) != len(set(ids))
            or len(ids) != BUDGET
            or ids[:INITIAL] != initial
            or not set(ids).issubset(training)
            or row["test"] != test.tolist()
            or p.shape != test.shape
            or not ((p >= 0) & (p <= 1)).all()
        ):
            raise ValueError(f"Invalid observations or predictions: {key}.")
        keys.add(key)
    if keys != expected or sorted(i for _, test in folds for i in test) != list(range(size)):
        raise ValueError("Replay coverage does not match the experiment plan.")


def summarize(rows, slump, bounds):
    lower, upper = bounds
    passing = (slump >= lower) & (slump <= upper)
    near = np.minimum(abs(slump - lower), abs(slump - upper)) <= 2
    results = []
    for (method, seed), records in pd.DataFrame(rows).groupby(["method", "seed"]):
        p = np.empty(len(slump))
        for record in records.itertuples():
            p[record.test] = record.probabilities
        errors = (p >= 0.5) != passing
        accepted = p >= THRESHOLD
        results.append(
            dict(
                method=method,
                seed=seed,
                error_rate=errors.mean(),
                near_boundary_error=errors[near].mean(),
                brier=((p - passing) ** 2).mean(),
                accepted=int(accepted.sum()),
                false_accepts=int((accepted & ~passing).sum()),
            )
        )
    return pd.DataFrame(results)


def candidate_window(pool, recipes):
    x = pool.x
    bounds = pool.constraint.bounds
    model = fit(x, pool.y[:, 1])
    water_column = recipes.columns.get_loc("Water")
    delta = WATER_TOLERANCE / (recipes.Water.max() - recipes.Water.min())
    water_offsets = x.new_tensor([-delta, 0, delta])
    scenarios = x[:, None, :].expand(-1, 3, -1).clone()
    scenarios[:, :, water_column] += water_offsets
    supported = ((scenarios >= 0) & (scenarios <= 1)).all(dim=(1, 2))
    nominal = predict(model, x, bounds)
    stress = predict(model, scenarios[supported].flatten(0, 1), bounds)
    if not torch.isfinite(nominal).all() or not torch.isfinite(stress).all():
        raise FloatingPointError("Nonfinite process window probabilities.")
    worst = np.full(len(x), np.nan)
    worst[supported.numpy()] = stress.reshape(-1, 3).min(dim=1).values.numpy()
    annotated = recipes.assign(
        observed_slump_cm=pool.y[:, 1].numpy(),
        observed_pass=pool.feasible(pool.y).numpy(),
        nominal_probability=nominal.numpy(),
        worst_scenario_probability=worst,
        status=np.where(worst >= THRESHOLD, "confirmation_candidate", "review"),
    )
    return annotated


def draw(window, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    scatter = ax.scatter(
        window.Water,
        window.SP,
        c=window.nominal_probability,
        vmin=0,
        vmax=1,
        cmap="viridis",
        edgecolor="black",
        linewidth=0.3,
    )
    selected = window[window.status == "confirmation_candidate"]
    ax.scatter(
        selected.Water,
        selected.SP,
        facecolors="none",
        edgecolors="red",
        s=125,
        linewidth=1.4,
        label="Confirmation candidates",
    )
    if len(selected):
        ax.legend()
    ax.set(
        xlabel="Water (kg/m³)",
        ylabel="Superplasticizer (kg/m³)",
        title="Process window on observed recipes (five other inputs vary)",
    )
    fig.colorbar(scatter, ax=ax, label="Model probability of slump in [10, 20] cm")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use a positive worker count and unique nonnegative seeds.")
    torch.set_num_threads(1)
    source = read_source("slump", args.data_dir)
    pool = load_pool("slump", args.data_dir)
    recipes = source.iloc[:, :8].set_index("No")
    passing = pool.feasible(pool.y).numpy()
    bounds = pool.constraint.bounds
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=914).split(pool.x, passing))
    x, slump = pool.x.numpy(), pool.y[:, 1].numpy()
    jobs = [
        (x, slump, bounds, training, test, fold, seed)
        for seed in args.seeds
        for fold, (training, test) in enumerate(folds)
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    with mp.get_context("spawn").Pool(args.workers) as workers:
        rows = [row for pair in workers.imap(replay, jobs) for row in pair]
    validate(rows, folds, args.seeds, len(pool.x))
    with (args.output / "replays.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summarize(rows, pool.y[:, 1].numpy(), bounds).to_csv(
        args.output / "validation.csv", index=False
    )
    with threadpool_limits(1):
        window = candidate_window(pool, recipes)
    window.to_csv(args.output / "candidate-window.csv")
    draw(window, args.output / "window.png")
    manifest = dict(
        base_commit=git_commit(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_url=SOURCES["slump"][0],
        source_sha256=SOURCES["slump"][1],
        bounds_cm=bounds,
        threshold=THRESHOLD,
        water_tolerance_kg_per_m3=WATER_TOLERANCE,
        initial=INITIAL,
        budget=BUDGET,
        seeds=args.seeds,
        python=platform.python_version(),
        packages={
            name: version(name)
            for name in (
                "torch",
                "botorch",
                "gpytorch",
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "matplotlib",
            )
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
