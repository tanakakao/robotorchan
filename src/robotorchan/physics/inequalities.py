"""Finite inequality observations via Gaussian assumed-density filtering."""

import math

import torch
from torch import Tensor


def inequality_probability(
    mean: Tensor, variance: Tensor, lower: Tensor, softness: float = 0.0
) -> Tensor:
    """Marginal probability of z + Gaussian slack >= lower, not a joint probability."""
    if not math.isfinite(softness) or softness < 0:
        raise ValueError("softness must be finite and nonnegative.")
    if not torch.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Variance must be finite and positive.")
    if not torch.isfinite(mean).all() or not torch.isfinite(lower).all():
        raise ValueError("Mean and threshold must be finite.")
    return torch.special.ndtr((mean - lower) / (variance + softness**2).sqrt())


def condition_gaussian_inequalities(
    mean: Tensor,
    covariance: Tensor,
    lower: Tensor,
    *,
    indices: tuple[int, ...],
    softness: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Moment-match sequential one-sided Gaussian observations.

    mean and covariance describe an unbatched joint latent Gaussian vector.
    Each distinct selected index contributes one event z_i + e_i >= lower_i,
    with independent Gaussian slack of standard deviation softness.
    One event is exact in its first two moments; multiple events use ADF.
    The returned Gaussian is not a truncated posterior and may violate bounds.
    """
    if mean.ndim != 1 or not mean.is_floating_point() or mean.numel() == 0:
        raise ValueError("Expected a nonempty floating joint mean vector.")
    n = mean.numel()
    if covariance.shape != (n, n) or lower.shape != (len(indices),):
        raise ValueError("Covariance or threshold shape does not match.")
    if any(t.dtype != mean.dtype or t.device != mean.device for t in (covariance, lower)):
        raise ValueError("All tensors must share dtype and device.")
    if not all(torch.isfinite(t).all() for t in (mean, covariance, lower)):
        raise ValueError("Gaussian moments and thresholds must be finite.")
    if not torch.allclose(covariance, covariance.T):
        raise ValueError("Covariance must be symmetric.")
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("Use distinct, nonempty inequality indices.")
    if any(type(i) is not int or not 0 <= i < n for i in indices):
        raise ValueError("Inequality index is out of range.")
    if not math.isfinite(softness) or softness < 0:
        raise ValueError("softness must be finite and nonnegative.")
    tolerance = 100 * torch.finfo(mean.dtype).eps * covariance.abs().max().clamp_min(1)
    if torch.linalg.eigvalsh(covariance).min() < -tolerance:
        raise ValueError("Covariance must be positive semidefinite.")
    for i, bound in zip(indices, lower, strict=True):
        column = covariance[:, i]
        variance = covariance[i, i] + softness**2
        if variance <= 0:
            raise ValueError("Selected inequality has no positive variance.")
        std = variance.sqrt()
        alpha = (mean[i] - bound) / std
        # Avoid subtraction of nearly equal large quantities in extreme tails.
        if alpha < -10:
            raise ValueError("Extreme negative standardized threshold; rescale or soften.")
        log_ratio = -0.5 * alpha.square() - 0.5 * math.log(2 * math.pi)
        ratio = torch.exp(log_ratio - torch.special.log_ndtr(alpha))
        reduction = (ratio * (ratio + alpha)).clamp(0, 1)
        mean = mean + column * (ratio / std)
        covariance = covariance - torch.outer(column, column) * (reduction / variance)
        covariance = (covariance + covariance.T) / 2
    return mean, covariance


def linearize_scalar_constraint(function, point: Tensor) -> tuple[Tensor, Tensor]:
    """Return value and gradient for a local first-order scalar constraint approximation.

    The caller supplies the expansion point and handles relinearization.
    No nonlinear constraint satisfaction guarantee is implied.
    """
    if point.ndim != 1 or not point.is_floating_point() or not torch.isfinite(point).all():
        raise ValueError("Expected a finite floating expansion vector.")
    with torch.enable_grad():
        x = point.detach().clone().requires_grad_()
        value = function(x)
        if value.ndim != 0 or not torch.isfinite(value):
            raise ValueError("Constraint must return a finite scalar.")
        gradient = torch.autograd.grad(value + 0 * x.sum(), x)[0]
    if not torch.isfinite(gradient).all():
        raise ValueError("Constraint gradient must be finite.")
    return value.detach(), gradient.detach()
