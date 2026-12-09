"""Blocked equipment-condition estimation on UCI hydraulic test-rig cycles.

Estimate annotated component settings, not remaining useful life.
Use sensor-only lagged features because previous condition labels are not
assumed available in deployment.
"""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.autoregression import autoregressive_features

SENSORS = ("TS1", "TS2", "TS3", "TS4", "VS1", "FS1", "FS2")
TARGETS = {
    "cooler": (0, (100, 20, 3)),
    "pump": (2, (0, 1, 2)),
    "accumulator": (3, (130, 115, 100, 90)),
}
METHODS = ("linear", "static_gp", "history_gp", "ordinal_gp", "history_ordinal_gp")
FOLDS = ((440, 660), (1100, 1320), (1760, 1980))


def load_archive(path):
    """Extract per-cycle sensor moments; exclude derived efficiency features."""
    with ZipFile(path) as outer:
        nested = [name for name in outer.namelist() if name.endswith(".zip")]
        raw = outer.read(nested[0]) if nested else path.read_bytes()
    with ZipFile(io.BytesIO(raw)) as archive:

        def matrix(name):
            matches = [p for p in archive.namelist() if Path(p).name == name + ".txt"]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {name} file")
            with archive.open(matches[0]) as stream:
                return np.loadtxt(stream)

        profile = matrix("profile")
        features = []
        for sensor in SENSORS:
            readings = matrix(sensor)
            if len(readings) != len(profile):
                raise ValueError("Cycle alignment mismatch")
            features.extend((readings.mean(1), readings.std(1)))
    x = torch.from_numpy(np.column_stack(features)).double()
    y = torch.from_numpy(profile).double()
    if len(x) != 2205 or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Unexpected source data")
    return x, y


def run(features, profile, target, train_end, test_end, method):
    """Train on earlier cycles; use only current and earlier sensor measurements."""
    column, levels = TARGETS[target]
    severity = torch.full((len(profile),), -1, dtype=torch.long)
    for rank, level in enumerate(levels):
        severity[profile[:, column] == level] = rank
    if (severity < 0).any():
        raise ValueError("Unknown component setting")
    times = torch.arange(len(features), dtype=features.dtype)
    history, decisions = autoregressive_features(times, features, response_lags=(0, 1, 2))
    # Common rows across methods; leave a two-cycle gap at the split.
    train = decisions < train_end - 2
    test = (decisions >= train_end) & (decisions < test_end)
    train_rows = torch.where(train)[0]
    # Cap dense training size via deterministic thinning, not target-dependent sampling.
    train_rows = train_rows[torch.linspace(0, len(train_rows) - 1, 160).long()]
    test_rows = torch.where(test)[0]
    x = history if method.startswith("history_") else history[:, : features.shape[1]]
    center = x[train_rows].mean(0)
    scale = x[train_rows].std(0).clamp_min(1e-6)
    x = (x - center) / scale
    labels = severity[decisions]
    raw = profile[decisions, column]
    train_x, test_x = x[train_rows], x[test_rows]
    started = time.perf_counter()
    if method == "linear":
        design = torch.cat((torch.ones_like(x[:, :1]), x), dim=1)
        weights = torch.linalg.lstsq(design[train_rows], raw[train_rows, None]).solution
        mean = (design[test_rows] @ weights).flatten()
        probs = None
        predicted = (mean[:, None] - x.new_tensor(levels)).abs().argmin(-1)
    elif method.endswith("ordinal_gp"):
        model = OrdinalSingleTaskGPClassifier(
            train_x,
            labels[train_rows],
            num_classes=len(levels),
            inducing_points=train_x[::5].clone(),
        )
        model.fit(epochs=20)
        model.eval()
        with torch.no_grad():
            probs = model.predict_proba(test_x)
        mean = probs @ x.new_tensor(levels)
        predicted = probs.argmax(-1)
    else:
        model = SingleTaskGP(train_x, raw[train_rows, None])
        model.fit(optimizer_kwargs={"options": {"maxiter": 8}})
        model.eval()
        with torch.no_grad():
            mean = model.posterior(test_x).mean.flatten()
        probs = None
        predicted = (mean[:, None] - x.new_tensor(levels)).abs().argmin(-1)
    truth = labels[test_rows]
    error = mean - raw[test_rows]
    result = {
        "target": target,
        "method": method,
        "train_end": train_end,
        "test_end": test_end,
        "n_train": len(train_rows),
        "count": len(test_rows),
        "levels": levels,
        "train_class_counts": torch.bincount(labels[train_rows], minlength=len(levels)).tolist(),
        "test_class_counts": torch.bincount(truth, minlength=len(levels)).tolist(),
        "rmse": float(error.square().mean().sqrt()),
        "mae": float(error.abs().mean()),
        "accuracy": float((predicted == truth).double().mean()),
        "ordinal_mae": float((predicted - truth).abs().double().mean()),
        "nll": None,
        "rps": None,
        "test_cycles": decisions[test_rows].tolist(),
        "observed": raw[test_rows].tolist(),
        "mean": mean.tolist(),
        "labels": truth.tolist(),
        "predicted": predicted.tolist(),
        "probabilities": None,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if probs is not None:
        onehot = torch.nn.functional.one_hot(truth, len(levels)).to(probs)
        result["nll"] = float(-probs.gather(1, truth[:, None]).clamp_min(1e-12).log().mean())
        result["rps"] = float(
            (probs.cumsum(-1) - onehot.cumsum(-1))[:, :-1].square().sum(-1).mean()
        )
        result["probabilities"] = probs.tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    features, profile = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "https://doi.org/10.24432/C5CW21",
        "license": "CC BY 4.0",
        "sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "sensors": SENSORS,
        "features": ["mean", "population_std"],
        "folds": FOLDS,
        "targets": TARGETS,
        "methods": METHODS,
        "seed": 10,
    }
    (args.output / "hydraulic_manifest.json").write_text(json.dumps(manifest, indent=2))
    with (args.output / "hydraulic_condition.jsonl").open("w") as stream:
        for target in TARGETS:
            for train_end, test_end in FOLDS:
                for method in METHODS:
                    torch.manual_seed(10)
                    row = run(features, profile, target, train_end, test_end, method)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()


if __name__ == "__main__":
    main()
