"""Temporal level-set AL benchmark for a moving two-dimensional process window."""

import math

import torch

from robotorchan.acquisition.temporal.information import (
    TemporalIntegratedVarianceReduction,
    TemporalLevelSetReduction,
    TemporalUncertainty,
)
from robotorchan.benchmarks.temporal_al import RandomUtility
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.temporal_active import run_temporal_al

METHODS = ("random", "uncertainty", "ivr", "level_set")


def run_temporal_level_set_benchmark(
    *,
    seed=0,
    rounds=4,
    q=1,
    delay=0.1,
    noise=0.02,
    num_candidates=16,
    fit_steps=3,
    grid_size=9,
    methods=METHODS,
):
    """Estimate the future region where latent quality margin is nonnegative.

    Evaluate after all observations arrive on a fixed future grid. False-safe
    rate is the fraction of truly unsafe grid points predicted safe.
    """
    if (
        rounds < 2
        or q < 1
        or not 0 <= delay <= 0.5
        or not math.isfinite(noise)
        or noise < 0
        or num_candidates < 2
        or fit_steps < 1
        or grid_size < 5
        or not methods
        or len(set(methods)) != len(methods)
        or any(method not in METHODS for method in methods)
    ):
        raise ValueError("Invalid temporal level-set benchmark settings")
    rng = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 0.25, 12, dtype=torch.double)
    X = torch.cat((t[:, None], torch.rand(12, 2, generator=rng, dtype=t.dtype)), -1)
    times = torch.linspace(0.35, 0.75, rounds, dtype=t.dtype)
    arrivals = times + delay
    bounds = X.new_tensor([[0, 0, 0], [1.5, 1, 1]])
    grid = torch.linspace(0, 1, grid_size, dtype=t.dtype)
    future = torch.cartesian_prod(X.new_tensor([1.3]), grid, grid)
    errors = torch.randn(12 + rounds * q, generator=rng, dtype=t.dtype) * noise
    variance = max(noise**2, 1e-4)

    def truth(z):
        time, x, y = z.unbind(-1)
        cx = 0.35 + 0.2 * time
        cy = 0.5 + 0.1 * torch.sin(4 * time)
        return 1 - ((x - cx) / 0.3).square() - ((y - cy) / 0.2).square()

    Y = (truth(X) + errors[:12])[:, None]
    actual = truth(future) >= 0
    rows = []
    for name in methods:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            index = 12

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
                if name == "level_set":
                    return TemporalLevelSetReduction(
                        model, future, threshold=0.0, observation_variance=variance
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
                num_candidates=num_candidates,
                seed=seed,
            )
            all_X = torch.cat((X, result.candidates.flatten(0, 1)))
            all_Y = torch.cat((Y, result.outcomes.flatten(0, 1)))
            model = fit_model(all_X, all_Y, float(arrivals[-1]))
            with torch.no_grad():
                posterior = model.posterior(future)
                mu = posterior.mean.squeeze(-1)
                sd = posterior.variance.squeeze(-1).clamp_min(1e-12).sqrt()
                probability = torch.special.ndtr(mu / sd)
                predicted = probability >= 0.5
                intersection = (actual & predicted).sum()
                union = (actual | predicted).sum()
                iou = intersection / union.clamp_min(1)
                false_safe = (~actual & predicted).sum() / (~actual).sum().clamp_min(1)
                false_reject = (actual & ~predicted).sum() / actual.sum().clamp_min(1)
                brier = (probability - actual.to(probability)).square().mean()
        rows.append(
            {
                "method": name,
                "seed": seed,
                "rounds": rounds,
                "q": q,
                "delay": delay,
                "noise": noise,
                "num_candidates": num_candidates,
                "fit_steps": fit_steps,
                "grid_size": grid_size,
                "observations": rounds * q,
                "iou": float(iou),
                "false_safe_rate": float(false_safe),
                "false_reject_rate": float(false_reject),
                "brier": float(brier),
            }
        )
    return rows
