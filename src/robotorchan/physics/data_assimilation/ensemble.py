"""Derivative-free Gaussian assimilation with ensemble or cubature points."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class EnsembleAssimilationResult:
    """Forecast and analysis moments; ensemble history is optional."""

    predicted_mean: Tensor
    predicted_covariance: Tensor
    filtered_mean: Tensor
    filtered_covariance: Tensor
    ensembles: Tensor | None


def _root(cov: Tensor) -> Tensor:
    if not torch.isfinite(cov).all() or not torch.allclose(cov, cov.T):
        raise ValueError("Expected finite symmetric covariance.")
    values, vectors = torch.linalg.eigh(cov)
    tolerance = 100 * torch.finfo(cov.dtype).eps * cov.abs().amax()
    if (values < -tolerance).any():
        raise ValueError("Expected positive semidefinite covariance.")
    return vectors * values.clamp_min(0).sqrt()


@torch.no_grad()
def ensemble_assimilation(
    times: Tensor,
    observations: Tensor,
    initial_mean: Tensor,
    initial_covariance: Tensor,
    *,
    transition: Callable[[Tensor, Tensor, Tensor], Tensor],
    observation: Callable[[Tensor, Tensor], Tensor],
    process_covariance: Callable[[Tensor, Tensor, Tensor], Tensor],
    observation_covariance: Tensor,
    ensemble_size: int | None = None,
    generator: torch.Generator | None = None,
    unscented_parameters: tuple[float, float, float] | None = None,
) -> EnsembleAssimilationResult:
    """Use symmetric sigma points or a stochastic ensemble Kalman filter.

    With ensemble_size=None, use 2*d equal-weight cubature sigma points
    (the unscented transform with alpha=1, beta=0, kappa=0).
    Otherwise use perturbed observations and sample covariance (N-1).
    Optionally specify (alpha, beta, kappa) for a scaled unscented transform
    instead of cubature. Negative covariance weights may cause numerical
    indefiniteness; materially indefinite covariances are rejected.
    Callbacks accept individual states, as in extended_kalman_filter.
    Process covariance is evaluated at the previous analysis mean.
    Missing sensor components are omitted. This is not a training objective.
    """
    d = initial_mean.numel()
    m = observations.shape[1] if observations.ndim == 2 else 0
    if (
        times.ndim != 1
        or not times.numel()
        or not times.is_floating_point()
        or not torch.isfinite(times).all()
        or not (times.diff() > 0).all()
        or initial_mean.shape != (d,)
        or not d
        or not m
        or observations.shape != (times.numel(), m)
        or torch.isinf(observations).any()
    ):
        raise ValueError("Invalid times, state or observations.")

    def check(value: Tensor, shape: tuple[int, ...]) -> None:
        if (
            value.shape != shape
            or value.dtype != times.dtype
            or value.device != times.device
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Expected finite aligned tensor.")

    check(initial_mean, (d,))
    check(initial_covariance, (d, d))
    check(observation_covariance, (m, m))
    check(observations.nan_to_num(), (times.numel(), m))
    torch.linalg.cholesky(observation_covariance)
    _root(observation_covariance)
    stochastic = ensemble_size is not None
    if stochastic and unscented_parameters is not None:
        raise ValueError("Unscented parameters cannot be combined with an ensemble size.")
    weighted = unscented_parameters is not None
    n = ensemble_size if ensemble_size is not None else 2 * d + int(weighted)
    if type(n) is not int or n < 2:
        raise ValueError("Ensemble size must be at least two.")
    denominator = n - 1 if stochastic else n
    scale = float(d)
    mean_weights = times.new_full((n,), 1 / n)
    cov_weights = times.new_full((n,), 1 / denominator)
    if unscented_parameters is not None:
        alpha, beta, kappa = unscented_parameters
        scale = alpha**2 * (d + kappa)
        if (
            not all(math.isfinite(v) for v in (alpha, beta, kappa, scale))
            or alpha <= 0
            or scale <= 0
        ):
            raise ValueError("Invalid scaled unscented transform parameters.")
        mean_weights.fill_(0.5 / scale)
        mean_weights[0] = 1 - d / scale
        cov_weights = mean_weights.clone()
        cov_weights[0] += 1 - alpha**2 + beta
        if not torch.isfinite(cov_weights).all():
            raise ValueError("Nonfinite unscented weights.")

    def noise(cov: Tensor) -> Tensor:
        return (
            torch.randn(
                (n, cov.shape[0]), dtype=times.dtype, device=times.device, generator=generator
            )
            @ _root(cov).T
        )

    def points(mean: Tensor, cov: Tensor) -> Tensor:
        if stochastic:
            return mean + noise(cov)
        offsets = _root(cov).T * scale**0.5
        if weighted:
            return mean + torch.cat((torch.zeros_like(mean)[None], offsets, -offsets))
        return mean + torch.cat((offsets, -offsets))

    def moments(samples: Tensor) -> tuple[Tensor, Tensor]:
        mean = (mean_weights[:, None] * samples).sum(0)
        centered = samples - mean
        return mean, centered.T @ (cov_weights[:, None] * centered)

    mean, cov = initial_mean, initial_covariance
    samples = points(mean, cov)
    pm, pc, fm, fc, history = [], [], [], [], []
    for i, time in enumerate(times):
        if i:
            previous = times[i - 1]
            Q = process_covariance(mean, previous, time)
            check(Q, (d, d))
            _root(Q)
            samples = torch.stack([transition(x, previous, time) for x in samples])
            check(samples, (n, d))
            if stochastic:
                samples = samples + noise(Q)
            else:
                mean, cov = moments(samples)
                samples = points(mean, cov + Q)
        mean, cov = moments(samples)
        pm.append(mean)
        pc.append(cov)
        mask = ~observations[i].isnan()
        if mask.any():
            predicted = torch.stack([observation(x, time) for x in samples])
            check(predicted, (n, m))
            predicted = predicted[:, mask]
            y_mean, y_cov = moments(predicted)
            R = observation_covariance[mask][:, mask]
            cross = (samples - mean).T @ (cov_weights[:, None] * (predicted - y_mean))
            S = y_cov + R
            gain = torch.linalg.solve(S, cross.T).T
            residual = observations[i, mask] - predicted
            if stochastic:
                samples = samples + (residual + noise(R)) @ gain.T
                mean, cov = moments(samples)
            else:
                centered = samples - mean - (predicted - y_mean) @ gain.T
                mean = mean + gain @ (observations[i, mask] - y_mean)
                cov = centered.T @ (cov_weights[:, None] * centered) + gain @ R @ gain.T
                cov = (cov + cov.T) / 2
                samples = points(mean, cov)
        fm.append(mean)
        fc.append(cov)
        if stochastic:
            history.append(samples)
    return EnsembleAssimilationResult(
        torch.stack(pm),
        torch.stack(pc),
        torch.stack(fm),
        torch.stack(fc),
        torch.stack(history) if stochastic else None,
    )
