"""Explicit dense covariance diagnostics for small sets of curves."""

import math

import torch
from botorch.posteriors import Posterior
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal
from linear_operator.operators import DenseLinearOperator
from torch import Tensor

from robotorchan.physics.integral import trapezoid_weights
from robotorchan.reduction.output import LinearOutputPosterior, joint_covariance


def check_curve_covariance_size(
    shape: tuple[int, ...], dtype: torch.dtype, max_bytes: int | None = None
) -> int:
    """Count bytes of one dense covariance for a mean shaped [...,q,m]."""
    if (
        len(shape) < 2
        or any(type(n) is not int or n < 1 for n in shape)
        or not dtype.is_floating_point
    ):
        raise ValueError("Expected positive dimensions [...,q,m] and floating dtype.")
    size = math.prod(shape[:-2]) * (shape[-2] * shape[-1]) ** 2 * torch.finfo(dtype).bits // 8
    if max_bytes is not None:
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("Expected a positive byte limit.")
        if size > max_bytes:
            raise MemoryError(f"Dense curve covariance needs {size} bytes, limit is {max_bytes}.")
    return size


def curve_covariance(
    posterior: Posterior,
    *,
    max_covariance_bytes: int | None = None,
    residual_covariance: Tensor | None = None,
    observation_variance: Tensor | None = None,
) -> Tensor:
    """Return joint covariance in candidate-major order, without changing draws.

    Start with a latent posterior. Optional residual covariance [...,q*m,q*m]
    and independent measurement variances [...,q,m] must match the full batch.
    Both terms are assumed independent of the latent process and each other.
    """
    if max_covariance_bytes is not None:
        mean = posterior.mean
        check_curve_covariance_size(mean.shape, mean.dtype, max_covariance_bytes)
    cov = joint_covariance(posterior)
    if residual_covariance is not None:
        r = residual_covariance
        if (
            r.shape != cov.shape
            or r.device != cov.device
            or r.dtype != cov.dtype
            or not torch.isfinite(r).all()
        ):
            raise ValueError("Expected finite residual covariance matching joint covariance.")
        tol = torch.finfo(r.dtype).eps * r.size(-1) * r.abs().amax((-1, -2))
        if ((r - r.mT).abs().amax((-1, -2)) > tol).any() or (
            torch.linalg.eigvalsh(r).amin(-1) < -tol
        ).any():
            raise ValueError("Residual covariance must be symmetric positive semidefinite.")
        cov = cov + (r + r.mT) * 0.5
    if observation_variance is not None:
        v = observation_variance
        if (
            v.shape != posterior.mean.shape
            or v.dtype != cov.dtype
            or v.device != cov.device
            or not torch.isfinite(v).all()
            or (v < 0).any()
        ):
            raise ValueError("Expected finite nonnegative observation variance matching the mean.")
        cov = cov + torch.diag_embed(v.flatten(-2))
    return cov


def _integration_weights(
    posterior: Posterior, grid: Tensor, interval: tuple[int, int] | None
) -> Tensor:
    mean = posterior.mean
    m = mean.size(-1)
    if grid.shape != (m,) or grid.device != mean.device or grid.dtype != mean.dtype:
        raise ValueError("Expected one matching physical grid for single-channel curves.")
    weights = trapezoid_weights(grid)
    if interval is not None:
        start, end = interval
        if type(start) is not int or type(end) is not int or not 0 <= start < end < m:
            raise ValueError("Expected inclusive node indices 0 <= start < end < m.")
        weights = torch.nn.functional.pad(
            trapezoid_weights(grid[start : end + 1]), (start, m - end - 1)
        )
    return weights


def curve_integral_moments(
    posterior: Posterior,
    grid: Tensor,
    *,
    interval: tuple[int, int] | None = None,
    max_covariance_bytes: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return joint trapezoidal area means [...,q] and covariance [...,q,q].

    interval selects inclusive grid indices. For responses in K over seconds,
    units are K s and (K s)^2 respectively.
    """
    weights = _integration_weights(posterior, grid, interval)
    mean = posterior.mean @ weights
    if isinstance(posterior, LinearOutputPosterior):
        latent = posterior.latent_posterior.mean
        check_curve_covariance_size(latent.shape, latent.dtype, max_covariance_bytes)
        return mean, posterior.projected_covariance(weights)
    cov = curve_covariance(posterior, max_covariance_bytes=max_covariance_bytes)
    q, m = posterior.mean.shape[-2:]
    blocks = cov.reshape(*cov.shape[:-2], q, m, q, m).transpose(-3, -2)
    return mean, (blocks @ weights) @ weights


def condition_on_curve_integrals(
    posterior: Posterior,
    grid: Tensor,
    observations: Tensor,
    noise_variance: Tensor,
    *,
    indices: Tensor | None = None,
    max_covariance_bytes: int | None = None,
    interval: tuple[int, int] | None = None,
) -> GPyTorchPosterior:
    """Condition joint single-channel curves on independent area measurements.

    interval selects inclusive grid indices. Observations and positive noise variances
    have shape [...,k], matching the posterior batch and the selected designs.
    By default k=q. Use physical area units and squared area units
    respectively. The update
    applies to this joint query only and leaves fitted parameters unchanged.
    """
    weights = _integration_weights(posterior, grid, interval)
    mean = posterior.mean
    check_curve_covariance_size(mean.shape, mean.dtype, max_covariance_bytes)
    h = torch.kron(torch.eye(mean.size(-2), device=mean.device, dtype=mean.dtype), weights[None])
    if indices is not None:
        if (
            indices.ndim != 1
            or not indices.numel()
            or indices.dtype != torch.long
            or indices.device != grid.device
            or (indices < 0).any()
            or (indices >= len(h)).any()
        ):
            raise ValueError("Expected valid design indices [k].")
        h = h[indices]
    for data in (observations, noise_variance):
        if (
            data.shape != (*mean.shape[:-2], len(h))
            or data.dtype != mean.dtype
            or data.device != mean.device
            or not torch.isfinite(data).all()
        ):
            raise ValueError(
                "Expected finite area readings and variances matching the joint query."
            )
    if (noise_variance <= 0).any():
        raise ValueError("Area sensor variances must be positive.")
    cov = curve_covariance(posterior)
    cross = cov @ h.T
    innovation = h @ cross + torch.diag_embed(noise_variance)
    root = torch.linalg.cholesky((innovation + innovation.mT) * 0.5)
    whitened = torch.linalg.solve_triangular(root, cross.mT, upper=False)
    flat = mean.flatten(-2)
    delta = (observations - flat @ h.T).unsqueeze(-1)
    correction = whitened.mT @ torch.linalg.solve_triangular(root, delta, upper=False)
    updated = cov - whitened.mT @ whitened
    distribution = MultitaskMultivariateNormal(
        (flat + correction.squeeze(-1)).reshape_as(mean),
        DenseLinearOperator((updated + updated.mT) * 0.5),
        interleaved=True,
    )
    return GPyTorchPosterior(distribution)
