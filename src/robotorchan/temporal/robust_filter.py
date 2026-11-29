"""Causal robust innovation reweighting for finite-state temporal models."""

from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.temporal.kalman import KalmanResult
from robotorchan.temporal.multivariate_state import multivariate_kalman_filter
from robotorchan.temporal.state_space import LinearStateSpace


@dataclass(frozen=True)
class RobustKalmanResult:
    """Approximate Gaussian state moments and per-time innovation weights."""

    kalman: KalmanResult
    weights: Tensor


def robust_kalman_filter(
    system: LinearStateSpace,
    times: Tensor,
    observations: Tensor,
    noise_variance: Tensor,
    *,
    df: float = 4.0,
    noise_covariance: Tensor | None = None,
    allow_repeated_times: bool = False,
) -> RobustKalmanResult:
    """Downweight large innovations using a Student-t-inspired scale weight.

    This is a causal Gaussian approximation, not exact Student-t filtering.
    The common weight for observed channels inflates their measurement
    covariance; missing rows get weight one. The working Gaussian score
    must not be interpreted as a normalized heavy-tailed likelihood.
    """
    weights: list[Tensor] = []
    result = multivariate_kalman_filter(
        system,
        times,
        observations,
        noise_variance,
        noise_covariance=noise_covariance,
        allow_repeated_times=allow_repeated_times,
        innovation_df=df,
        innovation_weights=weights,
    )
    return RobustKalmanResult(result, torch.stack(weights))
