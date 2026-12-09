"""Composable gray-box mean and covariance components."""

from collections.abc import Callable

import torch
from gpytorch.kernels import Kernel
from gpytorch.module import Module
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates
from robotorchan.physics.parameters import PhysicalParameter

PhysicalFunction = Callable[[Tensor], Tensor]


def _evaluate(function: PhysicalFunction, x: Tensor) -> Tensor:
    value = function(x)
    if not isinstance(value, Tensor) or value.shape != x.shape[:-1]:
        raise ValueError("Physical functions must return shape (..., n).")
    if value.dtype != x.dtype or value.device != x.device:
        raise ValueError("Physical functions must preserve input dtype and device.")
    if not torch.isfinite(value).all():
        raise ValueError("Physical functions must return finite values.")
    return value


class AffinePhysicalLaw(Module):
    """Physical-space baseline a(u) * g(u) + b(u).

    Scalars may be fixed or PhysicalParameter instances. Callables may
    implement input-dependent deterministic corrections. The residual GP
    is supplied separately through the ordinary GP covariance.
    """

    def __init__(
        self,
        physical_model: PhysicalFunction,
        *,
        scale: float | PhysicalParameter | PhysicalFunction = 1.0,
        offset: float | PhysicalParameter | PhysicalFunction = 0.0,
    ) -> None:
        super().__init__()
        self.physical_model = physical_model
        self.scale = PhysicalParameter(scale) if isinstance(scale, (int, float)) else scale
        self.offset = PhysicalParameter(offset) if isinstance(offset, (int, float)) else offset

    def forward(self, x: Tensor) -> Tensor:
        g = _evaluate(self.physical_model, x)
        a = (
            self.scale().to(x)
            if isinstance(self.scale, PhysicalParameter)
            else _evaluate(self.scale, x)
        )
        b = (
            self.offset().to(x)
            if isinstance(self.offset, PhysicalParameter)
            else _evaluate(self.offset, x)
        )
        return a * g + b


class ModulatedResidualKernel(Kernel):
    """Covariance of w(u) * delta(x) for deterministic physical-space w.

    The base kernel operates on model inputs. The physical weighting
    function is evaluated after the inverse input coordinate transform.
    If residuals are dimensionless and w has physical output units, use
    coordinates with the actual output scale to convert w to model units.
    """

    def __init__(
        self,
        base_kernel: Kernel,
        weight: PhysicalFunction,
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__()
        self.base_kernel = base_kernel
        self.weight = weight
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def _weight(self, x: Tensor) -> Tensor:
        value = _evaluate(self.weight, self.coordinates.to_physical_inputs(x))
        return value / self.coordinates.output_scale.to(value)

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Physical residual weights require the full feature vector.")
        w1, w2 = self._weight(x1), self._weight(x2)
        covariance = self.base_kernel(x1, x2, diag=diag, **params)
        if diag:
            return covariance * w1 * w2
        return covariance.to_dense() * w1.unsqueeze(-1) * w2.unsqueeze(-2)


class PhysicalCovarianceKernel(Kernel):
    """A supplied physical covariance in physical output units squared.

    The callback accepts physical inputs u1, u2, diag=bool and returns
    their joint covariance or paired diagonal. It must define a PSD
    kernel, not merely pointwise variances. PSD is a caller contract.
    """

    def __init__(
        self,
        covariance: Callable[..., Tensor],
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__()
        self.covariance = covariance
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def forward(
        self, x1: Tensor, x2: Tensor, diag: bool = False, **params
    ) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Physical covariance requires the full feature vector.")
        u1 = self.coordinates.to_physical_inputs(x1)
        u2 = self.coordinates.to_physical_inputs(x2)
        result = self.covariance(u1, u2, diag=diag)
        batch = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
        expected = (*batch, x1.shape[-2]) if diag else (*batch, x1.shape[-2], x2.shape[-2])
        if not isinstance(result, Tensor) or result.shape != expected:
            raise ValueError("Physical covariance has an invalid shape.")
        if result.dtype != x1.dtype or result.device != x1.device:
            raise ValueError("Physical covariance must preserve input dtype and device.")
        if not torch.isfinite(result).all():
            raise ValueError("Physical covariance must be finite.")
        return result / self.coordinates.output_scale.to(result).square()
