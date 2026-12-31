"""Sequential Gaussian assimilation for physical transition and observation maps."""

from collections.abc import Callable

import torch
from torch import Tensor

from robotorchan.physics.data_assimilation._validation import check_aligned_tensor
from robotorchan.temporal.kalman import KalmanResult


def _gaussian_measurement_update(
    mean: Tensor, cov: Tensor, H: Tensor, R: Tensor, residual: Tensor, eye: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Joseph update and innovation Cholesky factor for one validated measurement."""
    cross = cov @ H.T
    S = H @ cross + R
    if not torch.isfinite(S).all():
        raise ValueError("Innovation covariance must be finite.")
    chol = torch.linalg.cholesky(0.5 * S + 0.5 * S.T)
    K = torch.cholesky_solve(cross.T, chol).T
    mean = mean + K @ residual
    J = eye - K @ H
    cov = J @ cov @ J.T + K @ R @ K.T
    cov = (cov + cov.T) / 2
    return mean, cov, chol


def extended_kalman_filter(
    times: Tensor,
    observations: Tensor,
    initial_mean: Tensor,
    initial_covariance: Tensor,
    *,
    transition: Callable[[Tensor, Tensor, Tensor], Tensor],
    observation: Callable[[Tensor, Tensor], Tensor],
    process_covariance: Callable[[Tensor, Tensor, Tensor], Tensor],
    observation_covariance: Tensor,
) -> KalmanResult:
    """Assimilate vector observations using first-order Gaussian linearization.

    Initial moments describe the state at times[0]. Transition and process
    covariance receive (previous state mean, previous time, current time).
    Observation receives (state, time). Process covariance is discrete-time.
    NaN observation components are ignored; infinities are rejected.
    Augment the state to estimate uncertain physical parameters jointly.
    Covariances are in physical coordinates; no normalization is performed.
    The returned history supports the existing RTS smoother approximately.
    """
    if (
        times.ndim != 1
        or not times.numel()
        or not times.is_floating_point()
        or not torch.isfinite(times).all()
        or not (times.diff() > 0).all()
        or initial_mean.ndim != 1
        or not initial_mean.numel()
        or observations.ndim != 2
        or observations.shape[0] != times.numel()
        or not observations.shape[1]
    ):
        raise ValueError("Expected increasing times, vector states and observation rows.")
    d, m = initial_mean.numel(), observations.shape[1]

    def covariance(value: Tensor, dim: int, *, positive: bool = False) -> None:
        check_aligned_tensor(value, (dim, dim), times)
        if not torch.allclose(value, value.T):
            raise ValueError("Covariance must be symmetric.")
        if positive:
            torch.linalg.cholesky(value)
        else:
            scale = value.abs().amax().clamp_min(torch.finfo(value.dtype).tiny)
            if (torch.linalg.eigvalsh(value) < -100 * torch.finfo(value.dtype).eps * scale).any():
                raise ValueError("Covariance must be positive semidefinite.")

    check_aligned_tensor(initial_mean, (d,), times)
    covariance(initial_covariance, d)
    covariance(observation_covariance, m, positive=True)
    if (
        observations.dtype != times.dtype
        or observations.device != times.device
        or torch.isinf(observations).any()
    ):
        raise ValueError("Observations must align and may contain NaN only.")
    mean, cov = initial_mean, initial_covariance
    eye = torch.eye(d, dtype=times.dtype, device=times.device)
    pm, pc, fm, fc, matrices = [], [], [], [], []
    likelihood = times.new_zeros(())
    for i, time in enumerate(times):
        A = eye
        if i:
            previous = times[i - 1]
            A = torch.func.jacrev(transition, argnums=0)(mean, previous, time)
            Q = process_covariance(mean, previous, time)
            covariance(Q, d)
            mean = transition(mean, previous, time)
            check_aligned_tensor(mean, (d,), times)
            check_aligned_tensor(A, (d, d), times)
            cov = A @ cov @ A.T + Q
            cov = (cov + cov.T) / 2
        pm.append(mean)
        pc.append(cov)
        matrices.append(A)
        mask = ~observations[i].isnan()
        if mask.any():
            prediction = observation(mean, time)
            H = torch.func.jacrev(observation, argnums=0)(mean, time)
            check_aligned_tensor(prediction, (m,), times)
            check_aligned_tensor(H, (m, d), times)
            H = H[mask]
            R = observation_covariance[mask][:, mask]
            residual = observations[i, mask] - prediction[mask]
            mean, cov, chol = _gaussian_measurement_update(mean, cov, H, R, residual, eye)
            quadratic = residual @ torch.cholesky_solve(residual[:, None], chol).squeeze(-1)
            likelihood = likelihood - 0.5 * (
                mask.sum() * times.new_tensor(2 * torch.pi).log()
                + 2 * chol.diagonal().log().sum()
                + quadratic
            )
        fm.append(mean)
        fc.append(cov)
    return KalmanResult(
        torch.stack(pm),
        torch.stack(pc),
        torch.stack(fm),
        torch.stack(fc),
        torch.stack(matrices),
        likelihood,
    )
