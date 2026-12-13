"""Sequential Gaussian assimilation for physical transition and observation maps."""

from collections.abc import Callable

import torch
from torch import Tensor

from robotorchan.temporal.kalman import KalmanResult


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

    def aligned(value: Tensor, shape: tuple[int, ...]) -> None:
        if (
            value.shape != shape
            or value.dtype != times.dtype
            or value.device != times.device
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Expected finite aligned tensor.")

    def covariance(value: Tensor, dim: int, *, positive: bool = False) -> None:
        aligned(value, (dim, dim))
        if not torch.allclose(value, value.T):
            raise ValueError("Covariance must be symmetric.")
        if positive:
            torch.linalg.cholesky(value)
        else:
            scale = value.abs().amax().clamp_min(torch.finfo(value.dtype).tiny)
            if (torch.linalg.eigvalsh(value) < -100 * torch.finfo(value.dtype).eps * scale).any():
                raise ValueError("Covariance must be positive semidefinite.")

    aligned(initial_mean, (d,))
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
            A = torch.func.jacrev(lambda state: transition(state, previous, time))(mean)
            Q = process_covariance(mean, previous, time)
            covariance(Q, d)
            mean = transition(mean, previous, time)
            aligned(mean, (d,))
            aligned(A, (d, d))
            cov = A @ cov @ A.T + Q
            cov = (cov + cov.T) / 2
        pm.append(mean)
        pc.append(cov)
        matrices.append(A)
        mask = ~observations[i].isnan()
        if mask.any():
            prediction = observation(mean, time)
            H = torch.func.jacrev(lambda state: observation(state, time))(mean)
            aligned(prediction, (m,))
            aligned(H, (m, d))
            H = H[mask]
            R = observation_covariance[mask][:, mask]
            residual = observations[i, mask] - prediction[mask]
            cross = cov @ H.T
            S = H @ cross + R
            chol = torch.linalg.cholesky((S + S.T) / 2)
            K = torch.cholesky_solve(cross.T, chol).T
            mean = mean + K @ residual
            J = eye - K @ H
            cov = J @ cov @ J.T + K @ R @ K.T
            cov = (cov + cov.T) / 2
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
