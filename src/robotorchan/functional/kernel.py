"""GPyTorch covariances for sampled functions or their basis coefficients."""

import math

import torch
from gpytorch.kernels import Kernel, RBFKernel
from torch import Tensor

from robotorchan.physics.integral import trapezoid_weights


def _gram_factor(gram: Tensor) -> Tensor:
    """Factor a fixed symmetric PSD metric, retaining singular directions as zeros."""
    if gram.ndim != 2 or gram.size(0) != gram.size(1) or not torch.isfinite(gram).all():
        raise ValueError("Expected a finite square Gram matrix.")
    tol = torch.finfo(gram.dtype).eps * gram.size(0) * gram.abs().max()
    if (gram - gram.T).abs().max() > tol:
        raise ValueError("Gram matrix must be symmetric.")
    values, vectors = torch.linalg.eigh(0.5 * gram + 0.5 * gram.T)
    if values.min() < -tol:
        raise ValueError("Gram matrix must be positive semidefinite.")
    return vectors * values.clamp_min(0).sqrt()


class FunctionalKernel(Kernel):
    """Apply a native kernel to fixed physical L2, H1 or Gram features.

    Supply exactly one of grid [m] for sampled curves or gram [r,r] for
    coefficients. Inputs are [...,n,m] or [...,n,r] after active_dims.
    The default RBF has one trainable lengthscale. Metric data are fixed buffers.
    """

    def __init__(
        self,
        grid: Tensor | None = None,
        *,
        gram: Tensor | None = None,
        weights: Tensor | None = None,
        derivative_scale: float = 0.0,
        base_kernel: Kernel | None = None,
        active_dims: list[int] | None = None,
    ) -> None:
        if (grid is None) == (gram is None):
            raise ValueError("Supply exactly one of grid or gram.")
        metric = grid if grid is not None else gram
        if metric.dtype not in (torch.float32, torch.float64) or not metric.numel():
            raise ValueError("Expected nonempty float32 or float64 metric data.")
        if not math.isfinite(derivative_scale) or derivative_scale < 0:
            raise ValueError("derivative_scale must be finite and nonnegative.")
        base = RBFKernel() if base_kernel is None else base_kernel
        if base.active_dims is not None:
            raise ValueError("Select active_dims on FunctionalKernel before mapping features.")
        super().__init__(active_dims=active_dims, batch_shape=base.batch_shape)
        self.base_kernel = base.to(metric)
        factor = value_scale = slope_scale = None
        if gram is not None:
            if weights is not None or derivative_scale:
                raise ValueError(
                    "Grid weights and derivatives cannot modify a supplied Gram matrix."
                )
            factor = _gram_factor(gram.detach())
        else:
            if grid.ndim != 1:
                raise ValueError("Expected a shared one-dimensional grid.")
            grid = grid.detach()
            quadrature = trapezoid_weights(grid)
            if weights is None:
                weights = torch.ones_like(grid)
            if (
                weights.shape != grid.shape
                or weights.dtype != grid.dtype
                or weights.device != grid.device
                or not torch.isfinite(weights).all()
                or (weights < 0).any()
            ):
                raise ValueError("Expected matching finite nonnegative node weights.")
            weights = weights.detach()
            value_scale = (quadrature * weights).sqrt()
            if derivative_scale:
                interval_weight = (weights[1:] + weights[:-1]) / 2
                slope_scale = derivative_scale * (interval_weight / grid.diff()).sqrt()
        self.register_buffer("factor", factor)
        self.register_buffer("value_scale", value_scale)
        self.register_buffer("slope_scale", slope_scale)

    def features(self, x: Tensor) -> Tensor:
        """Map already selected curve columns to Euclidean features."""
        metric = self.factor if self.factor is not None else self.value_scale
        if (
            x.shape[-1:] != (metric.size(0),)
            or x.dtype != metric.dtype
            or x.device != metric.device
        ):
            raise ValueError("Input width, dtype and device must match the functional metric.")
        if self.factor is not None:
            return x @ self.factor
        values = x * self.value_scale
        if self.slope_scale is None:
            return values
        return torch.cat((values, x.diff(dim=-1) * self.slope_scale), -1)

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        """Evaluate with native GPyTorch parameter learning and diagonal support."""
        if params.get("last_dim_is_batch", False):
            raise ValueError("A complete curve is required per observation.")
        a = self.features(x1)
        b = a if x2 is x1 else self.features(x2)
        result = self.base_kernel(a, b, diag=diag, **params)
        return result if diag else result.to_dense()
