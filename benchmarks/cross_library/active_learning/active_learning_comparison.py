"""Run paired cross-library active learning under a fixed paid-label budget."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import warnings
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.optim import optimize_acqf
from scipy.special import entr
from threadpoolctl import threadpool_limits

from robotorchan.acquisition.active_learning.classification import PredictiveEntropy, qBALD
from robotorchan.acquisition.active_learning.straddle import qStraddle
from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.benchmarks.active_learning_problems import wave_margin
from robotorchan.models import SingleTaskGP

from ..surrogates import (
    classification_metrics,
    fit_classification_gp,
    fit_model,
    regression_metrics,
)

INITIAL, BUDGET, POOL, TEST, EPOCHS = 12, 8, 96, 256, 20
NOISE_RATE, INPUT_SD, THRESHOLD_BAND = 0.15, 0.08, 0.10
BOUNDS = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
CELLS = {
    "regression": (("random", 1), ("variance", 1), ("sklearn_variance", 1), ("variance", 2)),
    "binary": (
        ("random", 1),
        ("entropy", 1),
        ("sklearn_entropy", 1),
        ("entropy", 2),
        ("joint_bald", 2),
    ),
    "multiclass": (("random", 1), ("entropy", 1), ("sklearn_entropy", 1), ("entropy", 2)),
    "ordinal": (("random", 1), ("entropy", 1), ("sklearn_entropy", 1), ("entropy", 2)),
    "level_set": (
        ("random", 1),
        ("straddle", 1),
        ("sklearn_straddle", 1),
        ("continuous_random", 1),
        ("continuous_straddle", 1),
    ),
    "binary_label_noise": (("random", 1), ("entropy", 1), ("sklearn_entropy", 1)),
    "binary_input_uncertainty": (("random", 1), ("entropy", 1), ("sklearn_entropy", 1)),
}

SPECIALIST_CELLS = {
    scenario: (("specialist_random", 1), ("specialist_entropy", 1))
    for scenario in CELLS
    if scenario.startswith("binary") or scenario in ("multiclass", "ordinal")
}


def targets(scenario, x):
    a, b = x.unbind(dim=-1)
    signal = torch.sin(2 * torch.pi * a) + 0.6 * torch.cos(2 * torch.pi * b) + 0.3 * a
    if scenario == "regression":
        return signal.unsqueeze(-1)
    if scenario == "level_set":
        return wave_margin(x)
    if scenario == "multiclass":
        return torch.stack((signal, -signal, 2 * b - 0.3), dim=-1).argmax(dim=-1)
    if scenario == "ordinal":
        return torch.bucketize(signal, signal.new_tensor([-0.5, 0.5]))
    return (signal >= 0).long()


def observe(scenario, x, rng):
    if scenario == "regression":
        noise = torch.randn((len(x), 1), dtype=x.dtype, generator=rng)
        return targets(scenario, x) + 0.1 * noise
    if scenario == "binary_label_noise":
        flips = torch.rand(len(x), generator=rng) < NOISE_RATE
        return targets(scenario, x).bitwise_xor(flips.long())
    if scenario == "binary_input_uncertainty":
        displacement = INPUT_SD * torch.randn(x.shape, dtype=x.dtype, generator=rng)
        return targets(scenario, (x + displacement).clamp(0, 1))
    return targets(scenario, x)


def design(scenario, seed):
    rng = torch.Generator().manual_seed(seed)
    n_classes = 2 if scenario.startswith("binary") else 3
    for _ in range(1000):
        x = torch.rand(INITIAL, 2, dtype=torch.double, generator=rng)
        y = observe(scenario, x, rng)
        if y.is_floating_point() or y.unique().numel() == n_classes:
            break
    else:
        raise ValueError("Initial labeled set does not represent all classes.")
    engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed + 10_000_000)
    pool = engine.draw(POOL, dtype=torch.double)
    pool_y = observe(scenario, pool, rng)
    clean_scenario = "binary" if scenario.startswith("binary") else scenario
    test_x = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed + 20_000_000).draw(
        TEST, dtype=torch.double
    )
    test_y = targets(clean_scenario, test_x)
    if scenario == "regression":
        test_y = observe(scenario, test_x, rng)
    signature = hashlib.sha256()
    for values in (x, y, pool, pool_y, test_x, test_y):
        signature.update(values.numpy().tobytes())
    return x, y, pool, pool_y, test_x, test_y, signature.hexdigest()


def learner(task, policy, x, y, seed):
    if policy.startswith("specialist_"):
        from skactiveml.classifier import ParzenWindowClassifier

        model = ParzenWindowClassifier(
            metric_dict={"gamma": 8.0}, class_prior=0.1, random_state=seed
        ).fit(x.numpy(), y.numpy())

        def predict(z):
            return torch.from_numpy(model.predict_proba(z.numpy()))

        return model, predict
    if policy.startswith("sklearn_"):
        return None, fit_model(task, "sklearn_gp", x, y, seed, EPOCHS)
    if task == "regression":
        model = SingleTaskGP(x, y)
        model.fit()
        model.eval()

        def predict(z):
            posterior = model.posterior(z, observation_noise=True)
            return posterior.mean, posterior.variance

        return model, predict
    model = fit_classification_gp(task, x, y, EPOCHS)
    return model, model.predict_proba


def calibration_bins(task, probability, labels):
    if task == "binary":
        probabilities = {"positive": probability[:, 1]}
        outcomes = {"positive": labels}
    elif task == "ordinal":
        cumulative = probability.cumsum(dim=1)
        probabilities = {f"at_most_{k}": cumulative[:, k] for k in range(2)}
        outcomes = {f"at_most_{k}": labels <= k for k in range(2)}
    else:
        confidence, predicted = probability.max(dim=1)
        probabilities = {"top_label": confidence}
        outcomes = {"top_label": predicted == labels}

    result = {}
    for name, confidence in probabilities.items():
        bins = (confidence * 10).long().clamp_max(9)
        result[name] = []
        for idx in range(10):
            in_bin = bins == idx
            result[name].append(
                [
                    int(in_bin.sum()),
                    confidence[in_bin].sum().item(),
                    outcomes[name][in_bin].sum().item(),
                ]
            )
    return result


def evaluate(scenario, task, predict, test_y, model, test_x, *, terminal):
    prediction = predict(test_x)
    if task == "regression":
        mean, variance = prediction
        scores = regression_metrics(test_y, mean, variance)
        if model is not None:
            scores["integrated_posterior_variance"] = model.posterior(test_x).variance.mean().item()
        if scenario == "level_set":
            # The fixture is a sinusoidal curve y=h(x), so each x has one root.
            boundary_x = torch.linspace(0, 1, 32, dtype=torch.double)
            vertical = torch.linspace(0, 1, 65, dtype=torch.double)
            grid = torch.cartesian_prod(boundary_x, vertical)
            boundary_mean = model.posterior(grid).mean if model is not None else predict(grid)[0]
            estimated = vertical[boundary_mean.reshape(32, 65).abs().argmin(dim=1)]
            boundary = 0.5 + 0.2 * torch.sin(4 * torch.pi * boundary_x)
            mismatch = (mean >= 0) != (test_y >= 0)
            scores.update(
                level_set_error=mismatch.double().mean().item(),
                near_boundary_error=mismatch[test_y.abs() <= THRESHOLD_BAND].double().mean().item(),
                threshold_mae=(estimated - boundary).abs().mean().item(),
            )
        return scores, None
    scores = classification_metrics(task, test_y, prediction)
    bins = calibration_bins(task, prediction, test_y) if terminal or task == "ordinal" else None
    if task == "ordinal":
        gaps = [abs(total - observed) for event in bins.values() for _, total, observed in event]
        scores["cumulative_ece"] = sum(gaps) / (len(bins) * len(test_y))
    return scores, bins if terminal else None


def pick_pool(policy, model, predict, x, q, rng):
    rule = policy.removeprefix("sklearn_")
    if rule == "random":
        return torch.randperm(len(x), generator=rng)[:q]
    if model is None:
        prediction = predict(x)
        if rule == "entropy":
            score = torch.from_numpy(entr(prediction.numpy()).sum(axis=-1))
        else:
            mean, variance = prediction
            score = variance.squeeze(-1)
            if rule == "straddle":
                score = 1.96 * score.sqrt() - mean.squeeze(-1).abs()
    else:
        acquisitions = {
            "entropy": PredictiveEntropy,
            "joint_bald": PredictiveEntropy,
            "variance": qPosteriorVariance,
            "straddle": lambda gp: qStraddle(gp, target=0.0),
        }
        score = acquisitions[rule](model)(x.unsqueeze(-2))
    if not score.isfinite().all() or score.shape != (len(x),):
        raise ValueError("Invalid pool acquisition scores.")
    if rule == "joint_bald":
        pairs = torch.combinations(score.argsort(descending=True, stable=True)[:12], r=2)
        value = qBALD(model, num_samples=16)(x[pairs])
        if value.shape != (len(pairs),) or not value.isfinite().all():
            raise ValueError("Invalid joint BALD scores.")
        return pairs[value.argmax()]
    return score.argsort(descending=True, stable=True)[:q]


def pick_specialist(model, x, y, candidates, rng):
    from skactiveml.pool import UncertaintySampling

    seed = torch.randint(0, 2**31, (), generator=rng).item()
    strategy = UncertaintySampling(method="entropy", random_state=seed)
    indices = strategy.query(
        X=x.numpy(), y=y.numpy(), clf=model, fit_clf=False, candidates=candidates.numpy()
    )
    return torch.from_numpy(indices)


def pick_continuous(policy, model, x, rng):
    if policy == "continuous_random":
        return torch.rand((1, 2), dtype=x.dtype, generator=rng), False
    acquisition = qStraddle(model, target=0.0)
    candidate, _ = optimize_acqf(
        acquisition, BOUNDS, q=1, num_restarts=3, raw_samples=32, options={"maxiter": 25}
    )
    if not ((candidate >= 0) & (candidate <= 1)).all():
        raise ValueError("Continuous candidate is outside the domain.")
    if torch.cdist(candidate, x).min() >= 1e-6:
        return candidate.detach(), False
    # Repeated numerical optima get a distinct proposal from a fresh continuous sample.
    candidates = torch.rand((128, 2), dtype=x.dtype, generator=rng)
    candidates = candidates[torch.cdist(candidates, x).amin(dim=1) >= 1e-6]
    with torch.no_grad():
        best = acquisition(candidates.unsqueeze(-2)).argmax()
    return candidates[best : best + 1], True


def trial(job):
    scenario, policy, q, seed = job
    task = "regression" if scenario == "level_set" else scenario.split("_")[0]
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(seed + 30_000_000)
    row = dict(scenario=scenario, policy=policy, q=q, seed=seed, history=[], status="ok")
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            x, y, pool, pool_y, test_x, test_y, signature = design(scenario, seed)
            row["design_sha256"] = signature
            available = torch.arange(len(pool))
            for acquired in range(0, BUDGET + 1, q):
                torch.manual_seed(seed * 101 + acquired)
                start = perf_counter()
                model, predict = learner(task, policy, x, y, seed)
                fit_seconds = perf_counter() - start
                with torch.no_grad():
                    scores, calibration = evaluate(
                        scenario, task, predict, test_y, model, test_x, terminal=acquired == BUDGET
                    )
                if not all(torch.isfinite(torch.tensor(value)).item() for value in scores.values()):
                    raise FloatingPointError("A predictive metric is non-finite.")
                point = dict(labels=len(x), fit_seconds=fit_seconds, metrics=scores)
                row["history"].append(point)
                if acquired == BUDGET:
                    if calibration is not None:
                        row["calibration_bins"] = calibration
                    break
                start = perf_counter()
                if policy.startswith("continuous_"):
                    query, fallback = pick_continuous(policy, model, x, rng)
                    observed = targets(scenario, query)
                    point["fallback"] = fallback
                else:
                    candidates = pool[available]
                    with torch.no_grad():
                        if policy == "specialist_entropy":
                            indices = pick_specialist(model, x, y, candidates, rng)
                        else:
                            rule = "random" if policy == "specialist_random" else policy
                            indices = pick_pool(rule, model, predict, candidates, q, rng)
                    selected = available[indices]
                    query, observed = pool[selected], pool_y[selected]
                    point["pool_indices"] = selected.tolist()
                    available = available[~torch.isin(available, selected)]
                point["proposal_seconds"] = perf_counter() - start
                point["candidate"] = query.tolist()
                point["observation"] = observed.tolist()
                x, y = torch.cat((x, query)), torch.cat((y, observed))
        except (ModelFittingError, ValueError, RuntimeError, ArithmeticError) as error:
            row.update(status="error", error_type=type(error).__name__, error=str(error))
    row["warning_types"] = sorted({warning.category.__name__ for warning in caught})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 125)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--specialist", action="store_true", help="Run scikit-activeml baselines.")
    args = parser.parse_args()
    cells = SPECIALIST_CELLS if args.specialist else CELLS
    if (
        args.workers < 1
        or len(set(args.seeds)) != len(args.seeds)
        or any(not 0 <= seed < 1_000_000 for seed in args.seeds)
    ):
        parser.error("Use unique seeds in [0, 1000000) and a positive worker count.")
    source = Path(__file__).resolve()
    lock = source.parents[1] / "requirements" / "requirements-linux-x86_64-py312.lock"
    manifest = dict(
        commit=check_output(["git", "rev-parse", "HEAD"], cwd=source.parents[3], text=True).strip(),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
        platform=platform.platform(),
        python=platform.python_version(),
        versions={p: version(p) for p in ("torch", "botorch", "gpytorch", "scikit-learn", "scipy")},
        device="cpu",
        dtype="float64",
        numeric_threads=1,
        workers=args.workers,
        cells=cells,
        seeds=args.seeds,
        initial=INITIAL,
        additional_labels=BUDGET,
        pool=POOL,
        test=TEST,
        classification_epochs=EPOCHS,
        binary_flip_probability=NOISE_RATE,
        binary_input_displacement_sd=INPUT_SD,
        level_set_threshold_band=THRESHOLD_BAND,
        regression_observation_sd=0.1,
    )
    if args.specialist:
        specialist_lock = (
            source.parents[1] / "requirements" / "requirements-active-learning-specialist.lock"
        )
        manifest["specialist_lock_sha256"] = hashlib.sha256(
            specialist_lock.read_bytes()
        ).hexdigest()
        manifest["versions"]["scikit-activeml"] = version("scikit-activeml")
        manifest["specialist_parzen"] = {"gamma": 8.0, "class_prior": 0.1}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [
        (s, p, q, seed) for seed in args.seeds for s, policies in cells.items() for p, q in policies
    ]
    with ExitStack() as stack:
        streams = {
            scenario: stack.enter_context(
                (args.output / f"{scenario}.jsonl").open("x", buffering=1)
            )
            for scenario in cells
        }
        pool = stack.enter_context(mp.get_context("spawn").Pool(args.workers, maxtasksperchild=50))
        for row in pool.imap(trial, jobs, chunksize=1):
            streams[row["scenario"]].write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
