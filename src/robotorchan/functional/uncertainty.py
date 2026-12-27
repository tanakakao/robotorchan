"""Explicit dense covariance diagnostics for small sets of curves."""

import torch
from botorch.posteriors import Posterior
from torch import Tensor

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
