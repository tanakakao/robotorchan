"""Gaussian calibration likelihoods and local posterior inference.

Parameters are supplied in explicit coordinates by the caller. A prior on
physical coordinates must include the change-of-variables Jacobian if inference
is performed in transformed coordinates.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import MultivariateNormal


def gaussian_calibration_log_likelihood(
    observed: Tensor, predicted: Tensor, covariance: Tensor
) -> Tensor:
    """Marginal log likelihood with observation and discrepancy covariance.

    The covariance must be positive definite and include observation noise.
    All quantities use the same physical output units.
    """
    if observed.ndim != 1 or predicted.shape != observed.shape:
        raise ValueError("Expected matching one-dimensional observations.")
    if covariance.shape != (observed.numel(), observed.numel()):
        raise ValueError("Covariance must have shape (n, n).")
    if not torch.allclose(covariance, covariance.mT):
        raise ValueError("Covariance must be symmetric.")
    return MultivariateNormal(predicted, covariance_matrix=covariance).log_prob(observed)


@dataclass(frozen=True)
class CalibrationResult:
    """MAP estimate and optimization diagnostics."""

    mode: Tensor
    log_density: Tensor
    gradient_norm: Tensor


def fit_calibration_map(
    log_density: Callable[[Tensor], Tensor],
    initial: Tensor,
    *,
    max_iter: int = 100,
) -> CalibrationResult:
    """Optimize a differentiable scalar log posterior in unconstrained coordinates."""
    if initial.ndim != 1 or not initial.is_floating_point() or not torch.isfinite(initial).all():
        raise ValueError("Initial parameters must be a finite floating-point vector.")
    if initial.numel() == 0 or max_iter < 1:
        raise ValueError("Expected nonempty parameters and positive max_iter.")
    theta = initial.detach().clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([theta], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = -log_density(theta)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("Log density must be a finite scalar.")
        theta.grad = torch.autograd.grad(loss, theta)[0]
        return loss

    optimizer.step(closure)
    value = -closure()
    return CalibrationResult(theta.detach().clone(), value.detach(), theta.grad.norm().detach())


def calibration_laplace(
    log_density: Callable[[Tensor], Tensor], mode: Tensor
) -> MultivariateNormal:
    """Local Gaussian approximation; reject non-positive-definite curvature.

    The supplied mode must be an interior stationary point. No curvature
    regularization is silently applied.
    """
    if mode.ndim != 1 or mode.numel() == 0:
        raise ValueError("Expected a nonempty parameter vector.")
    precision = torch.autograd.functional.hessian(lambda t: -log_density(t), mode)
    precision = (precision + precision.mT) / 2
    if not torch.isfinite(precision).all():
        raise ValueError("Posterior curvature is not finite.")
    _, info = torch.linalg.cholesky_ex(precision)
    if info.item() != 0:
        raise ValueError("Posterior curvature is not positive definite.")
    return MultivariateNormal(mode.detach(), precision_matrix=precision.detach())
