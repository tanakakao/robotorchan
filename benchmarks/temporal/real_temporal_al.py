"""Replay budgeted sensor sampling on real, previously observed air quality data."""

import argparse
import json
import time
from pathlib import Path

import torch
from air_quality import load_archive
from botorch.models import ModelListGP

from robotorchan.acquisition.decoupled import qDecoupledExpectedPredictiveInformationGain
from robotorchan.acquisition.temporal.decoupled import TemporalDecoupledInformationGain
from robotorchan.acquisition.temporal.information import (
    TemporalIntegratedVarianceReduction,
    TemporalUncertainty,
)
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory

STARTS = (0, 24 * 60, 24 * 180)
SCALAR = ("random", "uncertainty", "ivr")
DECOUPLED = ("coupled", "cost_aware", "deadline_aware")


def prepare(values, start, columns):
    """Use an initial calibration period and preserve original time slots."""
    y = values[start : start + 96, columns].clone()
    x = torch.arange(len(y), dtype=y.dtype)[:, None] / 96
    center = torch.nanmean(y[:48], dim=0)
    scale = torch.nanmean((y[:48] - center).square(), dim=0).sqrt().clamp_min(1e-6)
    return x, (y - center) / scale, center, scale


def scalar(values, start, seed, method):
    x, y, center, scale = prepare(values, start, [0])
    initial = torch.where(torch.isfinite(y[:48, 0]))[0]
    # The replay assumes all scheduled measurement slots are queryable.
    # Native missing readings are excluded from the eligible pool for every method.
    pool = torch.where(torch.isfinite(y[48:72, 0]))[0] + 48
    target = x[72:]
    chosen = []
    rng = torch.Generator().manual_seed(seed)
    started = time.perf_counter()

    def fit(indices):
        model = SingleTaskGP(x[indices], y[indices])
        model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
        return model.eval()

    model = fit(initial)
    with torch.no_grad():
        before = model.posterior(target, observation_noise=True).mean
    # Choose one scheduled time per six-hour block, before that block begins.
    for begin in range(48, 72, 6):
        candidates = pool[(pool >= begin) & (pool < begin + 6)]
        if not len(candidates):
            continue
        with torch.no_grad():
            if method == "random":
                index = int(torch.randint(len(candidates), (), generator=rng))
            else:
                if method == "uncertainty":
                    acq = TemporalUncertainty(model, observation_variance=0.05)
                else:
                    acq = TemporalIntegratedVarianceReduction(
                        model, target, observation_variance=0.05
                    )
                index = int(acq(x[candidates, None, :]).argmax())
        chosen.append(int(candidates[index]))
        model = fit(torch.cat((initial, torch.tensor(chosen))))
    with torch.no_grad():
        after = model.posterior(target, observation_noise=True)
        mean = after.mean * scale + center
        variance = after.variance * scale.square()
    observed = y[72:] * scale + center
    valid = torch.isfinite(observed)
    error = mean[valid] - observed[valid]
    baseline_error = (before * scale + center)[valid] - observed[valid]
    return {
        "task": "scalar",
        "start_hour": start,
        "seed": seed,
        "method": method,
        "budget": 4,
        "spent": len(chosen),
        "selected_hours": chosen,
        "count": len(error),
        "initial_rmse": float(baseline_error.square().mean().sqrt()),
        "rmse": float(error.square().mean().sqrt()),
        "coverage": float((error.abs() <= 1.96 * variance[valid].sqrt()).double().mean()),
        "elapsed_seconds": time.perf_counter() - started,
    }


def decoupled(values, start, seed, method, deadline_hour):
    x, y, center, scale = prepare(values, start, [0, 1])
    initial = torch.isfinite(y[:48])
    rows = initial.any(-1)
    X = x[:48][rows]
    Y = y[:48][rows]
    mask = initial[rows]
    costs = x.new_tensor([2.0, 1.0])
    delays = x.new_tensor([4.0, 1.0]) / 96
    history = TemporalEvaluationHistory(
        X=X,
        Y=Y,
        mask=mask,
        start_times=X[:, 0],
        end_times=X[:, 0],
        arrival_times=X.expand(-1, 2),
        costs=mask.to(x) * costs,
    )
    target = x[72:]
    # These are hypothetical measurement costs and reporting delays.
    # The decision is a schedule for a single future measurement, not a live policy.
    clock = 48 / 96
    deadline = deadline_hour / 96
    budget = 3.0
    started = time.perf_counter()

    def fit(archive, now):
        # A pure time series has no design coordinate. Use independent scalar GPs
        # on the public resolved-history interface rather than a dynamic design GP.
        members = []
        for output in range(archive.Y.shape[1]):
            train_x, train_y = archive.training_data(output, now)
            member = SingleTaskGP(train_x, train_y)
            member.fit(optimizer_kwargs={"options": {"maxiter": 5}})
            members.append(member)
        return ModelListGP(*members).eval()

    def arrival(z):
        return z[..., 0, None] + delays

    model = fit(history, clock)
    masks = torch.tensor([[True, True], [True, False], [False, True]])
    if method == "coupled":
        masks = masks[:1]
    base = qDecoupledExpectedPredictiveInformationGain(
        model, target, masks[:1], x.new_tensor([0.05, 0.05])
    )
    acq = base
    if method == "deadline_aware":
        acq = TemporalDecoupledInformationGain(
            base, history, decision_time=clock, deadline=deadline, arrival=arrival
        )
    best = None
    # Enumerate the actual discrete time slots rather than optimizing off-grid.
    with torch.no_grad():
        before = model.posterior(target, observation_noise=True).mean
        for hour in range(48, 72, 3):
            candidate = x[hour : hour + 1]
            for paid in masks:
                if not torch.isfinite(y[hour, paid]).all():
                    continue
                cost = float(costs[paid].sum())
                if cost > budget:
                    continue
                acq.X_evaluation_mask = paid[None]
                value = float(acq(candidate[None])) / cost
                if best is None or value > best[0]:
                    best = (value, hour, paid.clone(), cost)
    if best is None:
        raise ValueError("No eligible measurement")
    _, hour, paid, cost = best
    candidate = x[hour : hour + 1]
    timely = paid & (arrival(candidate)[0] <= deadline)
    updated = TemporalEvaluationHistory(
        X=torch.cat((history.X, candidate)),
        Y=torch.cat((history.Y, y[hour : hour + 1].masked_fill(~paid, torch.nan))),
        mask=torch.cat((history.mask, paid[None])),
        start_times=torch.cat((history.start_times, candidate[:, 0])),
        end_times=torch.cat((history.end_times, candidate[:, 0])),
        arrival_times=torch.cat((history.arrival_times, arrival(candidate))),
        costs=torch.cat((history.costs, paid[None].to(x) * costs)),
    )
    terminal = fit(updated, deadline)
    with torch.no_grad():
        after = terminal.posterior(target, observation_noise=True)
    observed = y[72:] * scale + center
    mean = after.mean * scale + center
    variance = after.variance * scale.square()
    scores = []
    for j, name in enumerate(("CO", "temperature")):
        valid = torch.isfinite(observed[:, j])
        error = mean[valid, j] - observed[valid, j]
        initial_error = (before * scale + center)[valid, j] - observed[valid, j]
        scores.append(
            {
                "output": name,
                "count": len(error),
                "rmse": float(error.square().mean().sqrt()) if len(error) else None,
                "initial_rmse": (
                    float(initial_error.square().mean().sqrt()) if len(error) else None
                ),
                "coverage": (
                    float((error.abs() <= 1.96 * variance[valid, j].sqrt()).double().mean())
                    if len(error)
                    else None
                ),
            }
        )
    return {
        "task": "decoupled",
        "start_hour": start,
        "seed": seed,
        "method": method,
        "deadline_hour": deadline_hour,
        "budget": budget,
        "spent": cost,
        "selected_hour": hour,
        "paid": paid.tolist(),
        "timely": timely.tolist(),
        "scores": scores,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, values = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "real_temporal_al.jsonl").open("w") as stream:
        for start in STARTS:
            for seed in (10, 11, 12):
                for method in SCALAR:
                    torch.manual_seed(seed)
                    row = scalar(values, start, seed, method)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                for deadline in (60, 72):
                    for method in DECOUPLED:
                        torch.manual_seed(seed)
                        row = decoupled(values, start, seed, method, deadline)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()


if __name__ == "__main__":
    main()
