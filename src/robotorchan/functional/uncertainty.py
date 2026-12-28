"""Explicit dense covariance diagnostics for small sets of curves."""

import torch
from botorch.posteriors import Posterior
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal
from linear_operator.operators import DenseLinearOperator
from torch import Tensor

from robotorchan.physics.integral import trapezoid_weights
from robotorchan.reduction.output import joint_covariance


def curve_covariance(
    posterior: Posterior,
    *,
    residual_covariance: Tensor | None = None,
    observation_variance: Tensor | None = None,
) -> Tensor:
    """Return joint covariance in candidate-major order, without changing draws.

    Start with a latent posterior. Optional residual covariance [...,q*m,q*m]
    and independent measurement variances [...,q,m] must match the full batch.
    Both terms are assumed independent of the latent process and each other.
    """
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


def _integration_matrix(
    posterior: Posterior, grid: Tensor, interval: tuple[int, int] | None
) -> Tensor:
    mean = posterior.mean
    q, m = mean.shape[-2:]
    if grid.shape != (m,) or grid.device != mean.device or grid.dtype != mean.dtype:
        raise ValueError("Expected one matching physical grid for single-channel curves.")
    identity = torch.eye(q, dtype=mean.dtype, device=mean.device)
    weights = trapezoid_weights(grid)
    if interval is not None:
        start, end = interval
        if type(start) is not int or type(end) is not int or not 0 <= start < end < m:
            raise ValueError("Expected inclusive node indices 0 <= start < end < m.")
        weights = torch.nn.functional.pad(
            trapezoid_weights(grid[start : end + 1]), (start, m - end - 1)
        )
    return torch.kron(identity, weights[None])


def curve_integral_moments(
    posterior: Posterior, grid: Tensor, *, interval: tuple[int, int] | None = None
) -> tuple[Tensor, Tensor]:
    """Return joint trapezoidal area means [...,q] and covariance [...,q,q].

    interval selects inclusive grid indices. For responses in K over seconds,
    units are K s and (K s)^2 respectively.
    """
    h = _integration_matrix(posterior, grid, interval)
    return posterior.mean.flatten(-2) @ h.T, h @ curve_covariance(posterior) @ h.T


def condition_on_curve_integrals(
    posterior: Posterior,
    grid: Tensor,
    observations: Tensor,
    noise_variance: Tensor,
    *,
    indices: Tensor | None = None,
    interval: tuple[int, int] | None = None,
) -> GPyTorchPosterior:
    """Condition joint single-channel curves on independent area measurements.

    interval selects inclusive grid indices. Observations and positive noise variances
    have shape [...,k], matching the posterior batch and the selected designs.
    By default k=q. Use physical area units and squared area units
    respectively. The update
    applies to this joint query only and leaves fitted parameters unchanged.
    """
    h = _integration_matrix(posterior, grid, interval)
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
    mean = posterior.mean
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
