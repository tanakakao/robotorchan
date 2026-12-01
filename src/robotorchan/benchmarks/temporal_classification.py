"""Paired temporal classification benchmarks with reproducible chronological splits."""

import math

import torch
from torch import Tensor

from robotorchan.models.classification.binary.non_gp.sklearn import RandomForestBinaryClassifier
from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.multiclass.non_gp import (
    RandomForestMulticlassClassifier,
    RandomForestOrdinalClassifier,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.temporal.classification_forecast import (
    ClassificationForecastResult,
    classification_forecast,
)
from robotorchan.temporal.classification_recursive import recursive_classification_forecast
from robotorchan.temporal.classification_validation import (
    RollingClassificationResult,
    rolling_classification_backtest,
)

METHODS = ("frequency", "persistence", "gp", "forest", "recursive_joint", "recursive_marginal")
SCENARIOS = ("stationary", "nonstationary", "irregular", "delayed")
KINDS = ("binary", "multiclass", "ordinal")


def classification_benchmark_data(
    *, scenario: str, kind: str, seed: int, n: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate labels from a time-dependent categorical Markov process."""
    if scenario not in SCENARIOS or kind not in KINDS or n < 8:
        raise ValueError("Unknown scenario or kind, or insufficient observations")
    rng = torch.Generator().manual_seed(seed)
    if scenario == "irregular":
        times = (0.5 + torch.rand(n, generator=rng, dtype=torch.double)).cumsum(0)
        times = (times - times[0]) / (times[-1] - times[0])
    else:
        times = torch.linspace(0, 1, n, dtype=torch.double)
    c = 2 if kind == "binary" else 3
    labels = torch.empty(n, dtype=torch.long)
    labels[0] = torch.randint(c, (), generator=rng)
    for i in range(1, n):
        signal = (12 * times[i]).sin()
        if scenario == "nonstationary" and times[i] >= 0.5:
            signal = -signal + 0.7
        if kind == "multiclass":
            logits = torch.stack((signal, -signal, 0.5 * (20 * times[i]).cos()))
            logits[labels[i - 1]] += 0.8
            labels[i] = torch.multinomial(logits.softmax(-1), 1, generator=rng)[0]
        else:
            latent = signal + 0.6 * (labels[i - 1].double() - (c - 1) / 2)
            latent += 0.5 * torch.randn((), generator=rng, dtype=times.dtype)
            thresholds = times.new_tensor([0.0] if c == 2 else [-0.4, 0.4])
            labels[i] = torch.bucketize(latent, thresholds)
    available = times.clone()
    if scenario == "delayed":
        available[::3] += 2 / (n - 1)
    return times, labels, available


def run_classification_benchmark(
    *,
    method: str,
    scenario: str = "stationary",
    kind: str = "binary",
    seed: int = 0,
    n: int = 48,
    initial_size: int = 24,
    horizons: int = 3,
    stride: int = 4,
    num_samples: int = 64,
    fit_steps: int = 8,
) -> RollingClassificationResult:
    """Compare marginal and recursive forecasts on identical past-only splits.

    GP and forest use the physical target timestamp. Recursive methods
    use one-hot previous labels plus the target timestamp. With delayed
    labels, bridge the unknown tail from the latest resolved label before
    extracting the requested forecast horizon. Missing transition pairs
    are excluded from fitting. Baselines use Laplace-smoothed frequencies
    or a smoothed persistence distribution, avoiding artificial zero NLLs.
    """
    if method not in METHODS:
        raise ValueError("Unknown method")
    if (
        initial_size < 6
        or initial_size + horizons > n
        or min(horizons, stride, fit_steps) < 1
        or num_samples < 2
    ):
        raise ValueError("Invalid benchmark settings")
    times, labels, available = classification_benchmark_data(
        scenario=scenario, kind=kind, seed=seed, n=n
    )
    c = 2 if kind == "binary" else 3
    gp_cls = {
        "binary": BinarySingleTaskGPClassifier,
        "multiclass": MulticlassSingleTaskGPClassifier,
        "ordinal": OrdinalSingleTaskGPClassifier,
    }[kind]
    forest_cls = {
        "binary": RandomForestBinaryClassifier,
        "multiclass": RandomForestMulticlassClassifier,
        "ordinal": RandomForestOrdinalClassifier,
    }[kind]

    def fit(x, y):
        kwargs = {"num_classes": c} if c > 2 else {}
        if method == "forest":
            model = forest_cls(x, y, n_estimators=20, random_state=seed, **kwargs)
            model.fit()
        else:
            model = gp_cls(x, y, inducing_points=x[::2].clone(), **kwargs)
            model.fit(epochs=fit_steps)
        return model.eval()

    def predict(t, history, future):
        valid = ~torch.isnan(history)
        observed = history[valid].long()
        frequency = torch.bincount(observed, minlength=c).to(t) + 1
        frequency = frequency / frequency.sum()
        if method == "frequency":
            return ClassificationForecastResult(frequency.expand(horizons, -1))
        if method == "persistence":
            p = 0.1 * frequency
            p[observed[-1]] += 0.9
            return ClassificationForecastResult(p.expand(horizons, -1))
        if method in ("gp", "forest"):
            model = fit(t[valid, None], observed)
            with torch.no_grad():
                return classification_forecast(model, future[:, None])
        pair = valid[:-1] & valid[1:]
        previous = torch.nn.functional.one_hot(history[:-1][pair].long(), c).to(t)
        x = torch.cat((previous, t[1:][pair, None]), -1)
        model = fit(x, history[1:][pair].long())
        last = int(torch.where(valid)[0][-1])
        target = torch.cat((t[last + 1 :], future))
        with torch.no_grad():
            result = recursive_classification_forecast(
                model,
                history[last : last + 1],
                steps=len(target),
                response_lags=[0],
                future_features=target[:, None],
                num_samples=num_samples,
                mode="joint" if method == "recursive_joint" else "marginal",
            )
        return ClassificationForecastResult(result.probabilities[-horizons:])

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return rolling_classification_backtest(
            times,
            labels,
            origins=list(range(initial_size - 1, n - horizons, stride)),
            horizons=horizons,
            num_classes=c,
            predictor=predict,
            available_times=available,
            ordinal=kind == "ordinal",
        )


def classification_benchmark_summary(result: RollingClassificationResult, method: str) -> dict:
    """Return strict JSON-compatible horizon-wise classification scores."""
    metrics = result.metrics

    def values(tensor):
        if tensor is None:
            return None
        return [float(v) if math.isfinite(v) else None for v in tensor.tolist()]

    return {
        "method": method,
        "origins": result.origins.tolist(),
        "count": metrics.count.tolist(),
        "accuracy": values(metrics.accuracy),
        "nll": values(metrics.nll),
        "brier": values(metrics.brier),
        "ece": values(metrics.ece),
        "ordinal_mae": values(metrics.ordinal_mae),
        "ranked_probability_score": values(metrics.ranked_probability_score),
    }
