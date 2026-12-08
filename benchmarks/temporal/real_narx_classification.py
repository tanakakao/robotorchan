"""Chronological NARX and future ordinal/binary classification of air quality."""

import argparse
import json
import time
from pathlib import Path

import torch
from air_quality import load_archive

from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.autoregression import autoregressive_rows
from robotorchan.temporal.forecast import joint_forecast

STARTS = (0, 24 * 60, 24 * 180)
HORIZONS = (1, 3, 6)
METHODS = ("persistence", "linear_narx", "gp_nar", "gp_narx")
CLASS_METHODS = ("frequency", "persistence", "gp_nar", "gp_narx")


def prepare(values, start, horizon):
    """Pair NAR and NARX on identical finite features and target rows."""
    y = values[start : start + 240, :1]
    external = values[start : start + 240, 1:]
    times = torch.arange(len(y), dtype=y.dtype)
    data = autoregressive_rows(
        times,
        y,
        response_lags=(0, 1, 2),
        horizons=(horizon,),
        exogenous=external,
        exogenous_lags=(0, 1),
    )
    train = data.target_rows[:, 0] < 168
    test = data.decision_rows >= 167
    if int(train.sum()) < 8 or not test.any():
        raise ValueError("Insufficient paired chronological observations")
    assert data.target_rows[train].max() <= 167
    assert data.decision_rows[test].min() >= 167
    center = data.X[train].mean(0)
    scale = data.X[train].std(0).clamp_min(1e-6)
    return data, train, test, (data.X - center) / scale


def regression(data, train, test, z, method):
    started = time.perf_counter()
    if method == "persistence":
        mean = data.X[test, :1]
        variance = None
    elif method == "linear_narx":
        design = torch.cat((torch.ones_like(z[:, :1]), z), dim=-1)
        weights = torch.linalg.lstsq(design[train], data.Y[train]).solution
        mean = design[test] @ weights
        variance = None
    else:
        x = z[:, :3] if method == "gp_nar" else z
        model = SingleTaskGP(x[train], data.Y[train])
        model.fit(optimizer_kwargs={"options": {"maxiter": 8}})
        model.eval()
        with torch.no_grad():
            forecast = joint_forecast(model, x[test], observation_noise=True)
            mean, variance = forecast.mean, forecast.variance.clamp_min(1e-12)
    error = data.Y[test] - mean
    row = {
        "rmse": float(error.square().mean().sqrt()),
        "mae": float(error.abs().mean()),
        "nlpd": None,
        "coverage": None,
        "mean": mean.flatten().tolist(),
        "variance": None,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if variance is not None:
        nlpd = 0.5 * (torch.log(2 * torch.pi * variance) + error.square() / variance)
        row["nlpd"] = float(nlpd.mean())
        row["coverage"] = float((error.abs() <= 1.96 * variance.sqrt()).double().mean())
        row["variance"] = variance.flatten().tolist()
    return row


def classification(data, train, test, z, method, classes):
    """Define ordered concentration bands using training quantiles only."""
    quantiles = data.Y.new_tensor([0.5] if classes == 2 else [1 / 3, 2 / 3])
    cuts = torch.quantile(data.Y[train].flatten(), quantiles)
    labels = torch.bucketize(data.Y.flatten(), cuts)
    started = time.perf_counter()
    if method == "frequency":
        counts = torch.bincount(labels[train], minlength=classes).to(z) + 1
        probs = (counts / counts.sum()).expand(int(test.sum()), -1)
    elif method == "persistence":
        current = torch.bucketize(data.X[test, 0].contiguous(), cuts)
        probs = torch.nn.functional.one_hot(current, classes).to(z)
        probs = 0.95 * probs + 0.05 / classes
    else:
        x = z[:, :3] if method == "gp_nar" else z
        train_x = x[train]
        kwargs = {"inducing_points": train_x[::4].clone()}
        if classes == 2:
            model = BinarySingleTaskGPClassifier(train_x, labels[train, None].to(z), **kwargs)
        else:
            model = OrdinalSingleTaskGPClassifier(
                train_x, labels[train], num_classes=classes, **kwargs
            )
        model.fit(epochs=15)
        model.eval()
        with torch.no_grad():
            probs = model.predict_proba(x[test]).reshape(-1, classes)
    target = labels[test]
    onehot = torch.nn.functional.one_hot(target, classes).to(probs)
    return {
        "classes": classes,
        "thresholds": cuts.tolist(),
        "accuracy": float((probs.argmax(-1) == target).double().mean()),
        "nll": float(-probs.gather(-1, target[:, None]).clamp_min(1e-12).log().mean()),
        "brier": float((probs - onehot).square().sum(-1).mean()),
        "rps": float((probs.cumsum(-1) - onehot.cumsum(-1))[:, :-1].square().sum(-1).mean()),
        "ordinal_mae": float((probs.argmax(-1) - target).abs().double().mean()),
        "labels": target.tolist(),
        "probabilities": probs.tolist(),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, values = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "real_narx_classification.jsonl").open("w") as stream:
        for start in STARTS:
            for horizon in HORIZONS:
                data, train, test, z = prepare(values, start, horizon)
                common = {
                    "start_hour": start,
                    "horizon": horizon,
                    "n_train": int(train.sum()),
                    "count": int(test.sum()),
                    "decision_rows": data.decision_rows[test].tolist(),
                    "target_rows": data.target_rows[test, 0].tolist(),
                    "observed": data.Y[test, 0].tolist(),
                }
                for method in METHODS:
                    torch.manual_seed(10)
                    row = regression(data, train, test, z, method)
                    record = dict(common, task="regression", method=method, **row)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    stream.flush()
                for classes in (2, 3):
                    for method in CLASS_METHODS:
                        torch.manual_seed(10)
                        row = classification(data, train, test, z, method, classes)
                        record = dict(common, task="classification", method=method, **row)
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                        stream.flush()


if __name__ == "__main__":
    main()
