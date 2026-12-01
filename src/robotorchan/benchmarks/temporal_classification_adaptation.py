"""Paired prequential classification adaptation and calibration comparison."""

import torch

from robotorchan.benchmarks.temporal_classification import (
    KINDS,
    SCENARIOS,
    classification_benchmark_data,
    classification_benchmark_summary,
    run_classification_benchmark,
)
from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.temporal.classification_calibration import rolling_temperature_calibration
from robotorchan.temporal.classification_metrics import evaluate_classification_forecast
from robotorchan.temporal.classification_online import prequential_classification
from robotorchan.temporal.classification_validation import RollingClassificationResult
from robotorchan.temporal.drift import RetrainingPolicy

POLICIES = ("frozen", "full", "window", "adaptive")


def run_classification_adaptation_benchmark(
    *,
    kind: str = "binary",
    scenario: str = "nonstationary",
    seed: int = 0,
    n: int = 40,
    initial_size: int = 16,
    fit_steps: int = 5,
    window_size: int = 12,
) -> list[dict]:
    """Compare prequential refit policies and past-only marginal calibration.

    Refit policies share timestamps, targets, initial model and fitting budget
    per refit. The window policy uses the same periodic count as full refit.
    Calibration compares identical rolling GP predictions before/after scaling.
    These are two paired experiments, not one ranking of all rows.
    """
    if kind not in KINDS or scenario not in SCENARIOS:
        raise ValueError("Unknown scenario or classification kind")
    if not 6 <= initial_size < n - 2 or fit_steps < 1 or window_size < 2:
        raise ValueError("Invalid adaptation benchmark settings")
    t, y, available = classification_benchmark_data(scenario=scenario, kind=kind, seed=seed, n=n)
    c = 2 if kind == "binary" else 3
    ordinal = kind == "ordinal"
    cls = {
        "binary": BinarySingleTaskGPClassifier,
        "multiclass": MulticlassSingleTaskGPClassifier,
        "ordinal": OrdinalSingleTaskGPClassifier,
    }[kind]

    def fit(X, Y):
        kwargs = {"num_classes": c} if c > 2 else {}
        model = cls(X, Y, inducing_points=X[::2].clone(), **kwargs)
        model.fit(epochs=fit_steps)
        return model.eval()

    policies = {
        "frozen": RetrainingPolicy(warning_threshold=1e6, retrain_threshold=2e6),
        "full": RetrainingPolicy(
            warning_threshold=1e6, retrain_threshold=2e6, max_interval=4, min_interval=0
        ),
        "window": RetrainingPolicy(
            warning_threshold=1e6, retrain_threshold=2e6, max_interval=4, min_interval=0
        ),
        "adaptive": RetrainingPolicy(
            warning_threshold=1.0, retrain_threshold=2.0, min_interval=2, max_interval=8
        ),
    }
    rows = []
    for name, policy in policies.items():
        fit_count = 0

        def fit_selected(X, Y, name=name):
            nonlocal fit_count
            if name == "window" and fit_count:
                X, Y = X[-window_size:], Y[-window_size:]
            model = fit(X, Y)
            fit_count += 1
            return model

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            result = prequential_classification(
                t[:, None],
                y,
                t,
                initial_size=initial_size,
                num_classes=c,
                fit_model=fit_selected,
                policy=policy,
                available_times=available,
                window_size=window_size,
                allowance=0.1,
                ordinal=ordinal,
            )
        rolling = RollingClassificationResult(
            result.prediction_rows - 1,
            result.targets[:, None],
            result.probabilities[:, None],
            result.metrics,
        )
        row = classification_benchmark_summary(rolling, name)
        row.update(experiment="refit", fit_count=fit_count, actions=list(result.actions))
        rows.append(row)

    raw = run_classification_benchmark(
        method="gp",
        kind=kind,
        scenario=scenario,
        seed=seed,
        n=n,
        initial_size=initial_size,
        horizons=2,
        stride=2,
        fit_steps=fit_steps,
    )
    indices = raw.origins[:, None] + torch.arange(1, 3)
    calibrated = rolling_temperature_calibration(
        raw.probabilities,
        raw.targets,
        t[raw.origins],
        t[indices],
        available_times=available[indices],
        min_count=2,
        max_count=8,
        max_iter=15,
    )
    metrics = evaluate_classification_forecast(
        calibrated.probabilities, raw.targets, ordinal=ordinal
    )
    after = RollingClassificationResult(raw.origins, raw.targets, calibrated.probabilities, metrics)
    for name, result in (("uncalibrated", raw), ("temperature", after)):
        row = classification_benchmark_summary(result, name)
        row.update(experiment="calibration")
        if name == "temperature":
            row.update(
                temperatures=calibrated.temperatures.tolist(),
                calibration_count=calibrated.count.tolist(),
            )
        rows.append(row)
    for row in rows:
        row.update(seed=seed, kind=kind, scenario=scenario)
    return rows
