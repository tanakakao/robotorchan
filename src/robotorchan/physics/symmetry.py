"""Exact radial invariance and radial vector equivariance."""

import torch
from gpytorch.kernels import Kernel
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates
from robotorchan.physics.kernels import PhysicalFeatureKernel


def squared_radius(x: Tensor) -> Tensor:
    """Invariant feature for orthogonal actions on commensurate coordinates."""
    return x.square().sum(dim=-1, keepdim=True)


class RadialInvariantKernel(PhysicalFeatureKernel):
    """Exact scalar O(d) invariance via squared radius in physical space."""

    def __init__(
        self, base_kernel: Kernel, *, coordinates: AffinePhysicsCoordinates | None = None
    ) -> None:
        super().__init__(base_kernel, squared_radius, coordinates=coordinates)


class RadialEquivariantKernel(Kernel):
    """Covariance of f(u)=u*a(||u||²), with a scalar GP.

    Inputs append a discrete vector component index to spatial coordinates.
    The index is never passed through the physical coordinate mapping.
    This is an exactly O(d)-equivariant radial vector field, not a general
    matrix-valued equivariant kernel. Components use a common output unit.
    """

    def __init__(
        self,
        base_kernel: Kernel,
        *,
        spatial_dim: int,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__(batch_shape=base_kernel.batch_shape)
        if type(spatial_dim) is not int or spatial_dim < 1:
            raise ValueError("spatial_dim must be a positive integer.")
        self.spatial_dim = spatial_dim
        self.base_kernel = base_kernel
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def _split(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if x.shape[-1] != self.spatial_dim + 1:
            raise ValueError("Expected spatial coordinates and one component index.")
        index = x[..., -1]
        if (
            not torch.isfinite(index).all()
            or (index != index.round()).any()
            or (index < 0).any()
            or (index >= self.spatial_dim).any()
        ):
            raise ValueError("Invalid vector component index.")
        u = self.coordinates.to_physical_inputs(x[..., :-1])
        weight = u.gather(-1, index.long().unsqueeze(-1)).squeeze(-1)
        return squared_radius(u), weight

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Vector fields require spatial and component coordinates.")
        r1, w1 = self._split(x1)
        r2, w2 = self._split(x2)
        value = self.base_kernel(r1, r2, diag=diag, **params)
        if diag:
            return value * w1 * w2
        return value.to_dense() * w1.unsqueeze(-1) * w2.unsqueeze(-2)
