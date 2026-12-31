"""Finite-state coregionalization and multichannel Gaussian filtering."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from robotorchan.temporal.axis import validate_times
from robotorchan.temporal.kalman import KalmanResult, kalman_smoother
from robotorchan.temporal.state_space import LinearStateSpace, _validate_covariance

if TYPE_CHECKING:
    from robotorchan.physics.state_space import PhysicalLinearDynamics


def coregionalized_state_space(
    components: Sequence[LinearStateSpace], mixing: Tensor
) -> LinearStateSpace:
    """Combine independent scalar latent states through a fixed mixing matrix.

    mixing has shape (num_outputs, num_components). Each component may
    have a different Matérn order and time scale. For a separable finite
    spatial covariance, use its matrix factor as mixing and identical
    unit-variance temporal components.
    """
    if not components or mixing.ndim != 2 or mixing.shape[1] != len(components):
        raise ValueError("mixing must have one column per latent component")
    if not mixing.shape[0] or not mixing.is_floating_point() or not torch.isfinite(mixing).all():
        raise ValueError("mixing must be a finite floating matrix")
    for component in components:
        d = component.F.shape[0]
        if component.F.shape != (d, d) or component.H.shape != (1, d):
            raise ValueError("components must have scalar observation maps")
        if component.P_inf.shape != (d, d):
            raise ValueError("invalid component stationary covariance")
        for value in (component.F, component.P_inf, component.H):
            if value.dtype != mixing.dtype or value.device != mixing.device:
                raise ValueError("components and mixing must share dtype/device")
    H = torch.cat([mixing[:, i : i + 1] @ c.H for i, c in enumerate(components)], dim=-1)
    diffusion = None
    if all(c.diffusion is not None for c in components):
        diffusion = torch.block_diag(*(c.diffusion for c in components))
    return LinearStateSpace(
        torch.block_diag(*(c.F for c in components)),
        torch.block_diag(*(c.P_inf for c in components)),
        H,
        diffusion,
    )


def multivariate_kalman_filter(
    system: LinearStateSpace | PhysicalLinearDynamics,
    times: Tensor,
    observations: Tensor,
    noise_variance: Tensor,
    *,
    initial_moments: tuple[Tensor, Tensor] | None = None,
    allow_repeated_times: bool = False,
    noise_covariance: Tensor | None = None,
    innovation_df: float | None = None,
    innovation_weights: list[Tensor] | None = None,
) -> KalmanResult:
    """Filter multichannel observations, selecting only observed channels.

    initial_moments gives a Gaussian (mean, covariance) at times[0] before
    assimilating any measurements. The default for LinearStateSpace is its
    centered stationary prior. PhysicalLinearDynamics requires explicit moments.

    observations is (n, m). Noise is scalar, (m,), or (n, m), with
    independent Gaussian errors by default. Optional noise_covariance is
    an additional (m,m) or (n,m,m) positive semidefinite covariance.
    Errors at distinct times remain independent. NaN marks
    missing channels. State moments share the existing RTS interface.
    With innovation_df, an approximate Student-t-inspired innovation
    reweighting inflates R for large standardized residuals. The returned
    likelihood is then a Gaussian working score, not a Student-t likelihood.
    Optional innovation_weights receives one scalar weight per time.
    """
    validate_times(times)
    if innovation_df is not None and (not math.isfinite(innovation_df) or innovation_df <= 2):
        raise ValueError("innovation_df must be finite and greater than two")
    intervals = times.diff()
    if (intervals < 0).any() or (not allow_repeated_times and (intervals == 0).any()):
        raise ValueError("times must increase unless repeated times are enabled")
    d = system.F.shape[0] if system.F.ndim == 2 else 0
    if system.H.ndim != 2 or system.H.shape[1] != d:
        raise ValueError("invalid observation map")
    m = system.H.shape[0]
    if observations.shape != (len(times), m) or torch.isinf(observations).any():
        raise ValueError("observations must have shape (n, m); NaN marks missing channels")
    if noise_variance.shape not in (torch.Size(), torch.Size([m]), observations.shape):
        raise ValueError("noise variance must be scalar, (m,), or (n, m)")
    noise = noise_variance.expand_as(observations)
    if not torch.isfinite(noise).all() or (noise <= 0).any():
        raise ValueError("noise variance must be finite and positive")
    if noise_covariance is not None:
        if (
            noise_covariance.shape not in ((m, m), (len(times), m, m))
            or noise_covariance.dtype != times.dtype
            or noise_covariance.device != times.device
            or not torch.isfinite(noise_covariance).all()
            or not torch.allclose(noise_covariance, noise_covariance.transpose(-1, -2))
        ):
            raise ValueError("noise_covariance must be finite symmetric and match dtype/device")
        if (torch.linalg.eigvalsh(noise_covariance) < -100 * torch.finfo(times.dtype).eps).any():
            raise ValueError("noise_covariance must be positive semidefinite")
        noise_covariance = noise_covariance.expand(len(times), m, m)
    for value in (observations, noise, system.F, system.H):
        if value.dtype != times.dtype or value.device != times.device:
            raise ValueError("all tensors must share time dtype/device")
    if not d or not m or system.F.shape != (d, d):
        raise ValueError("invalid state matrices")
    if not torch.isfinite(system.F).all() or not torch.isfinite(system.H).all():
        raise ValueError("state matrices must be finite")
    if isinstance(system, LinearStateSpace):
        if (
            system.P_inf.shape != (d, d)
            or not torch.isfinite(system.P_inf).all()
            or (system.P_inf.dtype != times.dtype or system.P_inf.device != times.device)
        ):
            raise ValueError("invalid stationary covariance")
        if initial_moments is None:
            initial_moments = (times.new_zeros(d), system.P_inf)
        else:
            _validate_covariance(system.P_inf)
        if system.diffusion is not None:
            diffusion = system.diffusion
            if (
                diffusion.shape != (d, d)
                or diffusion.dtype != times.dtype
                or diffusion.device != times.device
                or not torch.isfinite(diffusion).all()
            ):
                raise ValueError("invalid state diffusion")
            _validate_covariance(diffusion)
    if initial_moments is None:
        raise ValueError("physical dynamics require initial_moments at the first time")
    mean, cov = initial_moments
    if (
        mean.shape != (d,)
        or cov.shape != (d, d)
        or any(
            v.dtype != times.dtype or v.device != times.device or not torch.isfinite(v).all()
            for v in (mean, cov)
        )
    ):
        raise ValueError("initial_moments must be finite and match state shape, dtype and device")
    _validate_covariance(cov)
    eye = torch.eye(d, dtype=times.dtype, device=times.device)
    pm, pc, fm, fc, transitions = [], [], [], [], []
    ll = times.new_zeros(())
    for i, time in enumerate(times):
        A = eye
        if i:
            A, Q = system.discretize(time - times[i - 1])
            mean = A @ mean
            cov = A @ cov @ A.T + Q
            cov = (cov + cov.T) * 0.5
        pm.append(mean)
        pc.append(cov)
        transitions.append(A)
        known = torch.isfinite(observations[i])
        weight = times.new_ones(())
        if known.any():
            H = system.H[known]
            R = torch.diag(noise[i, known])
            if noise_covariance is not None:
                R = R + noise_covariance[i][known][:, known]
            residual = observations[i, known] - H @ mean
            cross = cov @ H.T
            S = H @ cross + R
            chol = torch.linalg.cholesky((S + S.T) * 0.5)
            if innovation_df is not None:
                solved = torch.cholesky_solve(residual[:, None], chol).squeeze(-1)
                distance = residual @ solved
                weight = (innovation_df + len(residual)) / (innovation_df + distance)
                weight = weight.clamp(max=1.0, min=torch.finfo(times.dtype).eps)
                R = R / weight
                S = H @ cross + R
                chol = torch.linalg.cholesky((S + S.T) * 0.5)
            gain = torch.cholesky_solve(cross.T, chol).T
            mean = mean + gain @ residual
            J = eye - gain @ H
            cov = J @ cov @ J.T + gain @ R @ gain.T
            cov = (cov + cov.T) * 0.5
            solved = torch.cholesky_solve(residual[:, None], chol).squeeze(-1)
            ll = ll - 0.5 * (
                len(residual) * math.log(2 * math.pi)
                + 2 * chol.diagonal().log().sum()
                + residual @ solved
            )
        if innovation_weights is not None:
            innovation_weights.append(weight)
        fm.append(mean)
        fc.append(cov)
    return KalmanResult(
        torch.stack(pm),
        torch.stack(pc),
        torch.stack(fm),
        torch.stack(fc),
        torch.stack(transitions),
        ll,
    )


def multivariate_future_moments(
    system: LinearStateSpace, result: KalmanResult, last_time: Tensor, query: Tensor
) -> tuple[Tensor, Tensor]:
    """Joint latent output moments at future times (..., q).

    Returns mean (..., q, m) and interleaved covariance (..., q*m, q*m).
    Query order is preserved; duplicate times are allowed.
    """
    if (
        query.ndim < 1
        or not query.shape[-1]
        or query.dtype != system.F.dtype
        or query.device != system.F.device
        or not torch.isfinite(query).all()
        or (query < last_time).any()
    ):
        raise ValueError("query must contain finite future times on the system dtype/device")
    q = query.shape[-1]
    m = system.H.shape[0]
    A = torch.matrix_exp((query - last_time)[..., None, None] * system.F)
    projection = system.H @ A
    mean = projection @ result.filtered_mean[-1]
    delta = query.unsqueeze(-1) - query.unsqueeze(-2)
    pair_A = torch.matrix_exp(delta.abs()[..., None, None] * system.F)
    prior = system.H @ pair_A @ system.P_inf @ system.H.T
    prior = torch.where((delta >= 0)[..., None, None], prior, prior.transpose(-1, -2))
    reduction = system.P_inf - result.filtered_covariance[-1]
    correction = projection.unsqueeze(-3) @ reduction @ projection.unsqueeze(-4).transpose(-1, -2)
    cov = (prior - correction).transpose(-3, -2).reshape(*query.shape[:-1], q * m, q * m)
    return mean, (cov + cov.transpose(-1, -2)) * 0.5


def multivariate_smoothed_moments(
    system: LinearStateSpace,
    times: Tensor,
    y: Tensor,
    noise: Tensor,
    query: Tensor,
    *,
    projection: Tensor | None = None,
    noise_covariance: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Joint latent output moments for one arbitrary query vector.

    Merge unobserved query rows with training data and propagate RTS
    backward gains to recover the full interleaved output covariance.
    """
    n, q, m = len(times), len(query), system.H.shape[0]
    combined = torch.cat((times, query))
    order = combined.argsort(stable=True)
    observations = torch.cat((y, y.new_full((q, m), float("nan"))))[order]
    noises = torch.cat((noise.expand_as(y), y.new_ones((q, m))))[order]
    if noise_covariance is not None:
        observed_cov = noise_covariance.expand(n, m, m)
        noise_covariance = torch.cat((observed_cov, y.new_zeros((q, m, m))))[order]
    result = multivariate_kalman_filter(
        system,
        combined[order],
        observations,
        noises,
        allow_repeated_times=True,
        noise_covariance=noise_covariance,
    )
    means, covariances = kalman_smoother(result)
    positions = order.argsort()[n:]
    sorted_positions, permutation = positions.sort()
    H = system.H if projection is None else projection
    cross = result.filtered_covariance[:-1] @ result.transitions[1:].transpose(-1, -2)
    gains = torch.linalg.solve(result.predicted_covariance[1:], cross.transpose(-1, -2))
    gains = gains.transpose(-1, -2)
    indices = sorted_positions.tolist()
    blocks = {}
    for j, end in enumerate(indices):
        state_cross = covariances[end]
        blocks[j, j] = H @ state_cross @ H.T
        cursor = end
        for i in range(j - 1, -1, -1):
            start = indices[i]
            for k in range(cursor - 1, start - 1, -1):
                state_cross = gains[k] @ state_cross
            block = H @ state_cross @ H.T
            blocks[i, j] = block
            blocks[j, i] = block.T
            cursor = start
    inverse = permutation.argsort().tolist()
    cov = torch.cat([torch.cat([blocks[i, j] for j in inverse], dim=-1) for i in inverse], dim=-2)
    return means[positions] @ H.T, (cov + cov.T) * 0.5
