"""Differentiable filtering and smoothing for scalar observations at irregular times."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.temporal.axis import validate_times
from robotorchan.temporal.state_space import LinearStateSpace


@dataclass(frozen=True)
class KalmanResult:
    """Predicted and filtered state moments at each input time."""

    predicted_mean: Tensor
    predicted_covariance: Tensor
    filtered_mean: Tensor
    filtered_covariance: Tensor
    transitions: Tensor
    log_likelihood: Tensor


def kalman_filter(
    system: LinearStateSpace,
    times: Tensor,
    observations: Tensor,
    noise_variance: Tensor,
    *,
    allow_repeated_times: bool = False,
    retain_history: bool = True,
    initial_state: tuple[Tensor, Tensor, Tensor] | None = None,
) -> KalmanResult:
    """Filter centered scalar observations, skipping NaN (not infinity).

    The first state has the stationary prior. Noise variance may be scalar
    or one positive value per time. By default times must strictly increase;
    allow_repeated_times permits consecutive independent observations at one time.
    Missing observations contribute zero log likelihood. All moments remain
    differentiable with respect to model parameters. With retain_history=False,
    only the final row of each moment and transition is returned; smoothing
    requires the default full history. initial_state optionally supplies the
    previous filtered (time, mean, covariance) for a strictly later chunk.
    The returned log likelihood then covers only the new observations.
    """
    validate_times(times)
    intervals = times[1:] - times[:-1]
    if (intervals < 0).any() or (not allow_repeated_times and (intervals == 0).any()):
        raise ValueError("times must be strictly increasing unless repeated times are enabled")
    if observations.shape != times.shape or torch.isinf(observations).any():
        raise ValueError("observations must align with times and may contain NaN only")
    if noise_variance.ndim == 0:
        noise_variance = noise_variance.expand_as(times)
    if noise_variance.shape != times.shape:
        raise ValueError("noise_variance must be scalar or align with times")
    if not torch.isfinite(noise_variance).all() or (noise_variance <= 0).any():
        raise ValueError("noise_variance must be finite and positive")
    for value in (observations, noise_variance, system.F, system.P_inf, system.H):
        if value.dtype != times.dtype or value.device != times.device:
            raise ValueError("all tensors must share time dtype and device")
    d = system.F.shape[0]
    if system.H.shape != (1, d) or system.P_inf.shape != (d, d):
        raise ValueError("a scalar observation state-space system is required")
    eye = torch.eye(d, dtype=times.dtype, device=times.device)
    h = system.H.squeeze(0)
    m = times.new_zeros(d)
    P = system.P_inf
    if initial_state is not None:
        previous_time, m, P = initial_state
        if (
            previous_time.ndim != 0
            or m.shape != (d,)
            or P.shape != (d, d)
            or any(
                v.dtype != times.dtype or v.device != times.device or not torch.isfinite(v).all()
                for v in initial_state
            )
            or previous_time >= times[0]
        ):
            raise ValueError("initial_state must be finite, aligned and strictly before times")
    predicted_m, predicted_p, filtered_m, filtered_p, transitions = [], [], [], [], []
    log_likelihood = times.new_zeros(())
    for i, time in enumerate(times):
        if i == 0 and initial_state is None:
            A = eye
        else:
            previous = previous_time if i == 0 else times[i - 1]
            A, Q = system.discretize(time - previous)
            m = A @ m
            P = A @ P @ A.T + Q
            P = (P + P.T) * 0.5
        if retain_history or i == len(times) - 1:
            transitions.append(A)
            predicted_m.append(m)
            predicted_p.append(P)
        if not torch.isnan(observations[i]):
            residual = observations[i] - h @ m
            cross = P @ h
            S = h @ cross + noise_variance[i]
            gain = cross / S
            m = m + gain * residual
            # Joseph update preserves symmetry and avoids subtraction cancellation.
            J = eye - gain[:, None] * h[None, :]
            P = J @ P @ J.T + noise_variance[i] * torch.outer(gain, gain)
            P = (P + P.T) * 0.5
            log_likelihood = log_likelihood - 0.5 * (
                math.log(2 * math.pi) + S.log() + residual.square() / S
            )
        if retain_history or i == len(times) - 1:
            filtered_m.append(m)
            filtered_p.append(P)
    return KalmanResult(
        torch.stack(predicted_m),
        torch.stack(predicted_p),
        torch.stack(filtered_m),
        torch.stack(filtered_p),
        torch.stack(transitions),
        log_likelihood,
    )


def kalman_smoother(result: KalmanResult) -> tuple[Tensor, Tensor]:
    """Rauch-Tung-Striebel smoothed marginal state moments.

    Unlike filtering, smoothing uses future observations within the supplied
    sequence. Do not use smoothed states as past-only features.
    """
    means = [result.filtered_mean[-1]]
    covariances = [result.filtered_covariance[-1]]
    for i in range(len(result.filtered_mean) - 2, -1, -1):
        cross = result.filtered_covariance[i] @ result.transitions[i + 1].T
        gain = torch.linalg.solve(result.predicted_covariance[i + 1], cross.T).T
        mean = result.filtered_mean[i] + gain @ (means[-1] - result.predicted_mean[i + 1])
        covariance = (
            result.filtered_covariance[i]
            + gain @ (covariances[-1] - result.predicted_covariance[i + 1]) @ gain.T
        )
        means.append(mean)
        covariances.append((covariance + covariance.T) * 0.5)
    return torch.stack(means[::-1]), torch.stack(covariances[::-1])
