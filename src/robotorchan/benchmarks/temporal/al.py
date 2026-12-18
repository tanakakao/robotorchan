"""Paired synthetic regression benchmarks for temporal active learning."""

import math
from statistics import mean, stdev

import torch
from botorch.acquisition.acquisition import AcquisitionFunction

from robotorchan.acquisition.temporal.information import (
    TemporalConditionalVarianceReduction,
    TemporalIntegratedVarianceReduction,
    TemporalUncertainty,
)
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.temporal_active import run_temporal_al
from robotorchan.temporal.active_retention import TemporalDriftRetention

METHODS = ("random", "uncertainty", "ivr", "pending", "window", "drift")
SCENARIOS = ("stationary", "drift", "jump")


class RandomUtility(AcquisitionFunction):
    """Random scores for the same feasible candidate pool."""

    def forward(self, X):
        return torch.rand(X.shape[:-2], dtype=X.dtype, device=X.device)


def run_temporal_al_benchmark(
    *,
    scenario="drift",
    seed=0,
    rounds=4,
    q=1,
    delay=0.1,
    noise=0.05,
    num_candidates=16,
    fit_steps=3,
    methods=METHODS,
):
    """Compare methods on the same future grid after all labels have arrived."""
    if (
        scenario not in SCENARIOS
        or rounds < 2
        or q < 1
        or num_candidates < 2
        or fit_steps < 1
        or not math.isfinite(delay)
        or not 0 <= delay <= 0.5
        or not math.isfinite(noise)
        or noise < 0
        or not methods
        or len(set(methods)) != len(methods)
        or any(method not in METHODS for method in methods)
    ):
        raise ValueError("Invalid temporal AL benchmark settings")
    rng = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 0.25, 8, dtype=torch.double)
    X = torch.stack((t, torch.rand(8, generator=rng, dtype=t.dtype)), -1)
    times = torch.linspace(0.35, 0.75, rounds, dtype=t.dtype)
    arrivals = times + delay
    bounds = X.new_tensor([[0, 0], [1.5, 1]])
    grid = torch.linspace(0, 1, 21, dtype=t.dtype)
    future = torch.cartesian_prod(X.new_tensor([1.3, 1.4]), grid)
    errors = torch.randn(8 + rounds * q, generator=rng, dtype=t.dtype) * noise
    variance = max(noise**2, 1e-4)

    def truth(z):
        time, x = z.unbind(-1)
        shift = torch.zeros_like(time)
        if scenario == "drift":
            shift = 0.35 * time
        elif scenario == "jump":
            shift = 0.35 * (time >= 0.55).to(time)
        return torch.sin(2 * torch.pi * (x - shift))

    Y = (truth(X) + errors[:8])[:, None]
    rows = []
    for name in methods:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            index = 8
            policy = TemporalDriftRetention(window_size=4)

            def fit_model(x, y, clock):
                model = make_dynamic_gp(
                    x, y, decision_time=clock, train_Yvar=torch.full_like(y, variance)
                )
                model.fit(optimizer_kwargs={"options": {"maxiter": fit_steps}})
                return model.eval()

            def acquisition(model, clock, target, pending, name=name):
                if name == "random":
                    return RandomUtility(model)
                if name == "uncertainty":
                    return TemporalUncertainty(model, observation_variance=variance)
                if name == "pending":
                    return TemporalConditionalVarianceReduction(
                        model, future, observation_variance=variance, X_pending=pending
                    )
                return TemporalIntegratedVarianceReduction(
                    model, future, observation_variance=variance
                )

            def evaluate(z):
                nonlocal index
                value = (truth(z) + errors[index : index + len(z)])[:, None]
                index += len(z)
                return value

            result = run_temporal_al(
                X,
                Y,
                bounds,
                decision_times=times,
                target_times=times,
                available_times=arrivals,
                initial_available_times=t,
                fit_model=fit_model,
                make_acquisition=acquisition,
                evaluate=evaluate,
                q=q,
                window_size=6 if name == "window" else None,
                select_training=policy if name == "drift" else None,
                num_candidates=num_candidates,
                seed=seed,
            )
            all_X = torch.cat((X, result.candidates.flatten(0, 1)))
            all_Y = torch.cat((Y, result.outcomes.flatten(0, 1)))
            all_arrivals = torch.cat((t, arrivals.repeat_interleave(q)))
            order = torch.argsort(all_arrivals, stable=True)
            if name == "window":
                order = order[-6:]
            elif name == "drift":
                order = order[policy.mask(all_Y[order])]
            model = fit_model(all_X[order], all_Y[order], float(arrivals[-1]))
            with torch.no_grad():
                posterior = model.posterior(future)
                error = posterior.mean.squeeze(-1) - truth(future)
                var = posterior.variance.squeeze(-1).clamp_min(1e-12)
                rmse = error.square().mean().sqrt()
                nlpd = 0.5 * (math.log(2 * math.pi) + var.log() + error.square() / var)
                coverage = (error.abs() <= 1.96 * var.sqrt()).double().mean()
        rows.append(
            {
                "method": name,
                "scenario": scenario,
                "seed": seed,
                "rounds": rounds,
                "q": q,
                "delay": delay,
                "noise": noise,
                "num_candidates": num_candidates,
                "fit_steps": fit_steps,
                "observations": rounds * q,
                "rmse": float(rmse),
                "latent_nlpd": float(nlpd.mean()),
                "latent_coverage": float(coverage),
                "mean_variance": float(var.mean()),
            }
        )
    return rows


def summarize_temporal_al_benchmark(rows):
    """Aggregate independent seeds within identical experimental conditions."""
    keys = (
        "method",
        "scenario",
        "rounds",
        "q",
        "delay",
        "noise",
        "num_candidates",
        "fit_steps",
    )
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    summaries = []
    for key, group in groups.items():
        if len({row["seed"] for row in group}) != len(group):
            raise ValueError("Duplicate seed within benchmark condition")
        summary = dict(zip(keys, key, strict=True))
        summary["n"] = len(group)
        for metric in ("rmse", "latent_nlpd", "latent_coverage", "mean_variance"):
            values = [row[metric] for row in group]
            summary[metric + "_mean"] = mean(values)
            summary[metric + "_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(summary)
    return summaries
