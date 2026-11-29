"""Separate temporally correlated measurement errors from latent responses."""

from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.temporal.multivariate_state import multivariate_kalman_filter
from robotorchan.temporal.state_space import LinearStateSpace


@dataclass(frozen=True)
class CorrelatedObservationState:
    """Augmented independent signal and measurement-error states."""

    system: LinearStateSpace
    signal_projection: Tensor
    noise_projection: Tensor


def correlated_observation_state(
    signal: LinearStateSpace, measurement_error: LinearStateSpace
) -> CorrelatedObservationState:
    """Combine independent stationary signal and colored measurement noise.

    Both systems must expose the same number of observation channels.
    The augmented observation is signal plus error; projections separately
    recover the latent signal and colored error. White noise is supplied
    separately to the filter. This does not identify the two processes
    from data without additional assumptions.
    """
    if signal.H.ndim != 2 or measurement_error.H.ndim != 2:
        raise ValueError("observation maps must be matrices")
    if signal.H.shape[0] != measurement_error.H.shape[0]:
        raise ValueError("signal and measurement error must share output count")
    for system in (signal, measurement_error):
        d = system.F.shape[0]
        if (
            system.F.shape != (d, d)
            or system.P_inf.shape != (d, d)
            or system.H.shape[1] != d
        ):
            raise ValueError("invalid state-space matrix shapes")
        for value in (system.F, system.P_inf, system.H, system.diffusion):
            if value is not None and (
                value.dtype != signal.F.dtype
                or value.device != signal.F.device
                or not torch.isfinite(value).all()
            ):
                raise ValueError("state matrices must be finite and share dtype/device")
    H_signal = torch.cat((signal.H, torch.zeros_like(measurement_error.H)), dim=-1)
    H_noise = torch.cat((torch.zeros_like(signal.H), measurement_error.H), dim=-1)
    diffusion = None
    if signal.diffusion is not None and measurement_error.diffusion is not None:
        diffusion = torch.block_diag(signal.diffusion, measurement_error.diffusion)
    system = LinearStateSpace(
        torch.block_diag(signal.F, measurement_error.F),
        torch.block_diag(signal.P_inf, measurement_error.P_inf),
        H_signal + H_noise,
        diffusion,
    )
    return CorrelatedObservationState(system, H_signal, H_noise)


def filter_correlated_observations(
    state: CorrelatedObservationState,
    times: Tensor,
    observations: Tensor,
    white_noise_variance: Tensor,
    *,
    noise_covariance: Tensor | None = None,
    allow_repeated_times: bool = False,
):
    """Condition on signal plus colored error, with optional white cross-channel noise."""
    return multivariate_kalman_filter(
        state.system,
        times,
        observations,
        white_noise_variance,
        allow_repeated_times=allow_repeated_times,
        noise_covariance=noise_covariance,
    )


def observation_component_moments(
    state: CorrelatedObservationState, mean: Tensor, covariance: Tensor
) -> tuple[Tensor, Tensor]:
    """Return joint signal/error moments, preserving posterior cross-covariance.

    Input state moments have shape (...,d) and (...,d,d). Output means
    have shape (...,2,m); covariance (...,2*m,2*m), signal first.
    Independent prior components generally become dependent after conditioning.
    """
    H = torch.cat((state.signal_projection, state.noise_projection), dim=0)
    m = state.signal_projection.shape[0]
    projected_mean = (mean @ H.T).reshape(*mean.shape[:-1], 2, m)
    projected_cov = H @ covariance @ H.T
    return projected_mean, (projected_cov + projected_cov.transpose(-1, -2)) * 0.5
