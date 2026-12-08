"""Paired synthetic dynamic BO comparisons with a same-time analytic oracle."""

import math
import time
from statistics import mean, stdev

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.mlls import ExactMarginalLogLikelihood

from robotorchan.optim.dynamic_loop import run_dynamic_bo
from robotorchan.optim.trust_region.turbo import TuRBOState
from robotorchan.temporal.dynamic_metrics import dynamic_regret

METHODS = ("static", "full", "window", "discount", "restart", "adaptive", "ei", "ts", "trust")
BASELINES = ("random", "sobol")
SCENARIOS = ("periodic", "drift", "jump")


def run_dynamic_benchmark(
    *,
    scenario="periodic",
    seed=0,
    rounds=6,
    delay=0.0,
    speed=1.0,
    noise=0.0,
    num_candidates=32,
    fit_steps=5,
    methods=METHODS,
):
    """Return one row per method with paired initial data and observation noise.

    Noise is a standard deviation. Regret uses latent truth, not noisy observations.
    Static UCB refits using only arrived observations and omits the time coordinate.
    """
    if (
        scenario not in SCENARIOS
        or rounds < 2
        or num_candidates < 2
        or fit_steps < 1
        or not all(math.isfinite(v) for v in (delay, speed, noise))
        or delay < 0
        or speed <= 0
        or noise < 0
        or not methods
        or len(set(methods)) != len(methods)
        or any(method not in METHODS + BASELINES for method in methods)
    ):
        raise ValueError("Invalid dynamic benchmark settings")
    rng = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 0.25, 8, dtype=torch.double)
    X = torch.stack((t, torch.rand(8, generator=rng, dtype=t.dtype)), -1)
    times = torch.linspace(0.35, 0.85, rounds, dtype=t.dtype)
    arrivals = times + delay
    bounds = X.new_tensor([[0, 0], [1, 1]])
    errors = torch.randn(8 + rounds, generator=rng, dtype=t.dtype) * noise
    variance = max(noise**2, 0.01)

    def optimum(t):
        if scenario == "periodic":
            return 0.5 + 0.35 * torch.sin(2 * torch.pi * speed * t)
        if scenario == "drift":
            return (0.1 + 0.8 * speed * t).clamp(0, 1)
        return torch.where(speed * t < 0.55, 0.2, 0.8)

    def truth(z):
        return -(z[:, 1] - optimum(z[:, 0])).square()

    Y = (truth(X) + errors[:8])[:, None]
    rows = []
    for name in methods:
        started = time.perf_counter()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            if name in BASELINES:
                if name == "random":
                    design = torch.rand(
                        rounds, generator=torch.Generator().manual_seed(seed + 1)
                    )
                else:
                    design = (
                        torch.quasirandom.SobolEngine(1, scramble=True, seed=seed)
                        .draw(rounds)
                        .squeeze(-1)
                    )
                candidates = torch.stack((times, design.to(times)), dim=-1)
            elif name == "static":
                inputs, values = X.clone(), Y.clone()
                available = t.clone()
                selected = []
                for i, at in enumerate(times):
                    mask = available <= at
                    model = SingleTaskGP(
                        inputs[mask, 1:],
                        values[mask],
                        train_Yvar=torch.full_like(values[mask], variance),
                    )
                    fit_gpytorch_mll(
                        ExactMarginalLogLikelihood(model.likelihood, model),
                        optimizer_kwargs={"options": {"maxiter": fit_steps}},
                    )
                    model.eval()
                    pool = (
                        torch.quasirandom.SobolEngine(1, scramble=True, seed=seed + i)
                        .draw(num_candidates)
                        .to(X)
                    )
                    with torch.no_grad():
                        p = model.posterior(pool)
                        score = p.mean + 2**0.5 * p.variance.sqrt()
                    x = pool[score.argmax()].reshape(1, 1)
                    row = torch.cat((at.reshape(1, 1), x), -1)
                    inputs = torch.cat((inputs, row))
                    values = torch.cat((values, (truth(row) + errors[8 + i])[:, None]))
                    available = torch.cat((available, arrivals[i : i + 1]))
                    selected.append(row)
                candidates = torch.cat(selected)
            else:
                index = 0

                def evaluate(z):
                    nonlocal index
                    value = (truth(z) + errors[8 + index])[:, None]
                    index += 1
                    return value

                result = run_dynamic_bo(
                    X,
                    Y,
                    bounds,
                    times,
                    times,
                    evaluate,
                    available_times=arrivals,
                    method=name if name in ("ei", "ts") else "ucb",
                    retention=name if name in METHODS[1:6] else "full",
                    window_size=6,
                    half_life=0.15,
                    restart_interval=3,
                    noise_variance=variance,
                    trust_region=TuRBOState(dim=1, batch_size=1) if name == "trust" else None,
                    num_candidates=num_candidates,
                    fit_steps=fit_steps,
                    seed=seed,
                )
                candidates = result.candidates[:, 0]
        elapsed = time.perf_counter() - started
        latent = truth(candidates)
        regret = dynamic_regret(latent, torch.zeros_like(latent))
        rows.append(
            {
                "method": name,
                "scenario": scenario,
                "seed": seed,
                "delay": delay,
                "speed": speed,
                "noise": noise,
                "rounds": rounds,
                "num_candidates": num_candidates,
                "fit_steps": fit_steps,
                "cumulative_regret": float(regret.cumulative[-1]),
                "mean_dynamic_regret": float(regret.cumulative[-1]) / rounds,
                "instantaneous_regret": (-latent).tolist(),
                "cumulative_regret_curve": regret.cumulative.tolist(),
                "decision_times": times.tolist(),
                "selected_x": candidates[:, 1].tolist(),
                "elapsed_seconds": elapsed,
                "tracking_error": float((candidates[:, 1] - optimum(times)).abs().mean()),
            }
        )
    return rows


def summarize_dynamic_benchmark(rows):
    """Aggregate seeds without mixing experimental conditions."""
    groups = {}
    keys = (
        "method",
        "scenario",
        "delay",
        "speed",
        "noise",
        "rounds",
        "num_candidates",
        "fit_steps",
    )
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    summaries = []
    for key, group in groups.items():
        if len({row["seed"] for row in group}) != len(group):
            raise ValueError("Duplicate seed within benchmark condition")
        summary = dict(zip(keys, key, strict=True))
        summary["n"] = len(group)
        for metric in ("cumulative_regret", "tracking_error"):
            values = [row[metric] for row in group]
            summary[metric + "_mean"] = mean(values)
            summary[metric + "_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(summary)
    return summaries
