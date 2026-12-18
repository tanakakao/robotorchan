"""Seeded physical assimilation comparison on a nonlinear scalar process."""

import math
from time import perf_counter

import torch
from torch import Tensor

from robotorchan.physics.data_assimilation.ensemble import ensemble_assimilation
from robotorchan.physics.data_assimilation.extended_kalman import extended_kalman_filter
from robotorchan.physics.data_assimilation.variational import variational_assimilation
from robotorchan.temporal.particle_filter import bootstrap_particle_filter

METHODS = ("ekf", "cubature", "ukf", "enkf", "particle", "weak_4dvar")
SCENARIOS = ("linear", "nonlinear")


def assimilation_data(*, scenario: str, seed: int, n: int) -> tuple[Tensor, Tensor, Tensor]:
    """Generate latent truth and noisy partial observations on irregular times."""
    if scenario not in SCENARIOS or n < 3:
        raise ValueError("Unknown scenario or insufficient observations.")
    rng = torch.Generator().manual_seed(seed)
    times = (0.5 + torch.rand(n, generator=rng, dtype=torch.double)).cumsum(0)
    times = times - times[0]
    truth = [torch.randn(1, generator=rng, dtype=times.dtype)]
    for i in range(1, n):
        dt = times[i] - times[i - 1]
        truth.append(
            _transition(truth[-1], dt, scenario)
            + 0.15 * torch.randn(1, generator=rng, dtype=times.dtype)
        )
    states = torch.stack(truth)
    observations = _observe(states, scenario)
    observations = observations + 0.3 * torch.randn(states.shape, generator=rng, dtype=times.dtype)
    observations[2::5] = float("nan")
    return times, states, observations


def _transition(state: Tensor, dt: Tensor, scenario: str) -> Tensor:
    drift = -0.2 * state if scenario == "linear" else -0.3 * state.tanh()
    return state + dt * drift


def _observe(state: Tensor, scenario: str) -> Tensor:
    return state if scenario == "linear" else state + 0.2 * state.square()


def run_assimilation_benchmark(
    *,
    method: str,
    scenario: str = "nonlinear",
    seed: int = 0,
    n: int = 24,
    ensemble_size: int = 256,
) -> dict:
    """Return latent-state errors and runtime for a common seeded realization.

    Filter scores are causal analysis errors, not forecasts; 4D-Var uses
    the whole window and is reported separately. Particle and ensemble
    sampling use independent RNGs from the simulated observations.
    """
    if method not in METHODS or ensemble_size < 2:
        raise ValueError("Unknown method or invalid ensemble size.")
    times, truth, observations = assimilation_data(scenario=scenario, seed=seed, n=n)
    initial = times.new_zeros(1)
    prior = times.new_ones((1, 1))
    Q = prior * 0.15**2
    R = prior * 0.3**2

    def transition(state, t0, t1):
        return _transition(state, t1 - t0, scenario)

    def observation(state, time):
        return _observe(state, scenario)

    rng = torch.Generator().manual_seed(seed + 10000)
    start = perf_counter()
    if method == "weak_4dvar":
        result = variational_assimilation(
            times,
            observations,
            initial,
            prior,
            transition=transition,
            observation=observation,
            observation_covariance=R,
            process_covariance=Q,
        )
        mean, variance = result.trajectory, None
    elif method == "particle":
        particles = torch.randn((ensemble_size, 1), generator=rng, dtype=times.dtype)

        def propagate(x, i, generator):
            return transition(x, times[i], times[i + 1]) + 0.15 * torch.randn(
                x.shape, generator=generator, dtype=x.dtype
            )

        def log_prob(x, y, i):
            return -0.5 * ((_observe(x, scenario) - y) / 0.3).square().sum(-1)

        result = bootstrap_particle_filter(
            particles,
            observations,
            transition=propagate,
            observation_log_prob=log_prob,
            generator=rng,
        )
        mean, variance = result.mean, result.covariance.diagonal(dim1=-2, dim2=-1)
    else:
        kwargs = dict(
            transition=transition,
            observation=observation,
            process_covariance=lambda state, t0, t1: Q,
            observation_covariance=R,
        )
        if method == "ekf":
            result = extended_kalman_filter(times, observations, initial, prior, **kwargs)
        else:
            result = ensemble_assimilation(
                times,
                observations,
                initial,
                prior,
                **kwargs,
                ensemble_size=ensemble_size if method == "enkf" else None,
                generator=rng,
                unscented_parameters=(1.0, 2.0, 0.0) if method == "ukf" else None,
            )
        mean = result.filtered_mean
        variance = result.filtered_covariance.diagonal(dim1=-2, dim2=-1)
    elapsed = perf_counter() - start
    error = mean - truth
    coverage = None
    nlpd = None
    if variance is not None:
        variance = variance.clamp_min(1e-12)
        coverage = float((error.abs() <= 1.96 * variance.sqrt()).double().mean())
        terms = math.log(2 * math.pi) + variance.log() + error.square() / variance
        nlpd = float(0.5 * terms.mean())
    return {
        "method": method,
        "scenario": scenario,
        "seed": seed,
        "n": n,
        "evaluation": "window" if method == "weak_4dvar" else "causal_analysis",
        "rmse": float(error.square().mean().sqrt()),
        "mae": float(error.abs().mean()),
        "gaussian_nlpd": nlpd,
        "coverage_95": coverage,
        "seconds": elapsed,
    }
