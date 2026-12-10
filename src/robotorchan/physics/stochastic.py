"""Shared latent Gaussian corrections and non-Gaussian product predictions."""

import math

import torch
from gpytorch.kernels import Kernel
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates
from robotorchan.physics.discrepancy import ModulatedResidualKernel, PhysicalFunction, _evaluate


class SharedLatentResidualKernel(ModulatedResidualKernel):
    """Covariance of a shared latent process in physical prediction and residual.

    Let G=m+a*h and delta=b*h+e, with h independent of e. This kernel
    represents (a+b)*h; add an independent kernel for e in model units.
    The two loading functions are in physical output units. Their signs
    control the cross-covariance without sacrificing positive semidefiniteness.
    """

    def __init__(
        self,
        base_kernel: Kernel,
        physical_loading: PhysicalFunction,
        residual_loading: PhysicalFunction,
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__(base_kernel, physical_loading, coordinates=coordinates)
        self.residual_loading = residual_loading

    def _weight(self, x: Tensor) -> Tensor:
        u = self.coordinates.to_physical_inputs(x)
        total = _evaluate(self.weight, u) + _evaluate(self.residual_loading, u)
        return total / self.coordinates.output_scale.to(total)


def independent_product_moments(
    mean_g: Tensor,
    cov_g: Tensor,
    mean_delta: Tensor,
    cov_delta: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact first two moments of G*(1+delta) for independent random vectors.

    Means have shape (..., n), covariances (..., n, n). The inputs must
    share shape, dtype and device; covariance validity is a caller contract.
    Independence refers to the two entire random vectors, not to points
    within each vector. The resulting distribution is generally non-Gaussian.
    """
    if mean_g.ndim < 1 or mean_g.shape != mean_delta.shape:
        raise ValueError("Means must have the same shape (..., n).")
    expected = (*mean_g.shape, mean_g.shape[-1])
    if cov_g.shape != expected or cov_delta.shape != expected:
        raise ValueError("Covariances must have shape (..., n, n).")
    if not mean_g.is_floating_point():
        raise ValueError("Inputs must be floating point tensors.")
    for value in (mean_g, cov_g, mean_delta, cov_delta):
        if value.dtype != mean_g.dtype or value.device != mean_g.device:
            raise ValueError("Inputs must share dtype and device.")
        if not torch.isfinite(value).all():
            raise ValueError("Inputs must be finite.")
    m = 1 + mean_delta
    mean = mean_g * m
    covariance = (
        cov_g * cov_delta
        + cov_g * m.unsqueeze(-1) * m.unsqueeze(-2)
        + cov_delta * mean_g.unsqueeze(-1) * mean_g.unsqueeze(-2)
    )
    return mean, covariance


def multiply_correction_samples(physical_samples: Tensor, residual_samples: Tensor) -> Tensor:
    """Combine paired joint draws as G*(1+delta), preserving sample axes.

    Draw independently for independent components; for dependent components
    supply paired draws from their joint distribution. This function does
    not fit or condition the components, or impose Gaussianity.
    """
    if physical_samples.shape != residual_samples.shape:
        raise ValueError("Paired draws must have identical shapes.")
    if not physical_samples.is_floating_point():
        raise ValueError("Draws must be floating point tensors.")
    if (
        physical_samples.dtype != residual_samples.dtype
        or physical_samples.device != residual_samples.device
    ):
        raise ValueError("Draws must share dtype and device.")
    if not torch.isfinite(physical_samples).all() or not torch.isfinite(residual_samples).all():
        raise ValueError("Draws must be finite.")
    return physical_samples * (1 + residual_samples)


def product_expected_log_likelihood(
    target: Tensor,
    mean_g: Tensor,
    var_g: Tensor,
    mean_delta: Tensor,
    var_delta: Tensor,
    noise_variance: Tensor,
) -> Tensor:
    """Expected Gaussian observation log likelihood for G*(1+delta).

    Independent variational marginals for G and delta are assumed. The
    product itself is not approximated as Gaussian. All inputs are
    pointwise tensors of equal shape, except scalar noise is allowed.
    The return is unreduced, for use in a variational objective with
    separate KL penalties for the two latent processes.
    """
    if target.numel() == 0 or not target.is_floating_point():
        raise ValueError("Targets must be nonempty floating point tensors.")
    for value in (mean_g, var_g, mean_delta, var_delta, noise_variance):
        if value.dtype != target.dtype or value.device != target.device:
            raise ValueError("Inputs must share dtype and device.")
        if not torch.isfinite(value).all():
            raise ValueError("Inputs must be finite.")
    if not torch.isfinite(target).all():
        raise ValueError("Targets must be finite.")
    if any(value.shape != target.shape for value in (mean_g, var_g, mean_delta, var_delta)):
        raise ValueError("Latent marginal shapes must match targets.")
    if noise_variance.ndim != 0 and noise_variance.shape != target.shape:
        raise ValueError("Noise must be scalar or match targets.")
    if (var_g < 0).any() or (var_delta < 0).any() or (noise_variance <= 0).any():
        raise ValueError("Latent variances must be nonnegative and noise strictly positive.")
    h = 1 + mean_delta
    mean = mean_g * h
    variance = var_g * var_delta + var_g * h.square() + var_delta * mean_g.square()
    squared_error = (target - mean).square() + variance
    return -0.5 * (math.log(2 * math.pi) + noise_variance.log() + squared_error / noise_variance)
