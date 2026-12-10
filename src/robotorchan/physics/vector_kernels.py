"""Analytic RBF vector covariances with differential constraints."""

import torch
from gpytorch.kernels import Kernel
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates


class _ConstrainedVectorRBF(Kernel):
    """Component-index covariance of a constrained vector field."""

    has_lengthscale = True
    divergence_free = False

    def __init__(
        self,
        *,
        spatial_dim: int,
        coordinates: AffinePhysicsCoordinates | None = None,
        **kwargs,
    ) -> None:
        if type(spatial_dim) is not int or spatial_dim < 2:
            raise ValueError("spatial_dim must be an integer of at least two.")
        if kwargs.get("ard_num_dims") not in (None, 1) or kwargs.get("active_dims") is not None:
            raise ValueError("Use one isotropic lengthscale and full input coordinates.")
        super().__init__(**kwargs)
        self.spatial_dim = spatial_dim
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def _split(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if x.shape[-1] != self.spatial_dim + 1:
            raise ValueError("Expected spatial coordinates and a component index.")
        ids = x[..., -1]
        if (
            not torch.isfinite(ids).all()
            or (ids != ids.round()).any()
            or (ids < 0).any()
            or (ids >= self.spatial_dim).any()
        ):
            raise ValueError("Invalid vector component index.")
        return self.coordinates.to_physical_inputs(x[..., :-1]), ids.long()

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Vector kernels require the full input.")
        u, i = self._split(x1)
        v, j = self._split(x2)
        if not diag:
            u, v = u.unsqueeze(-2), v.unsqueeze(-3)
            i, j = i.unsqueeze(-1), j.unsqueeze(-2)
        delta = u - v
        scale = self.lengthscale.squeeze(-1)
        if not diag:
            scale = scale.unsqueeze(-1)
        r = delta / scale.unsqueeze(-1)
        i, j = torch.broadcast_tensors(i, j)
        ri = r.gather(-1, i.expand(r.shape[:-1]).unsqueeze(-1)).squeeze(-1)
        rj = r.gather(-1, j.expand(r.shape[:-1]).unsqueeze(-1)).squeeze(-1)
        r2 = r.square().sum(dim=-1)
        identity = (i == j).to(r)
        if self.divergence_free:
            polynomial = (self.spatial_dim - 1 - r2) * identity + ri * rj
            polynomial = polynomial / (self.spatial_dim - 1)
        else:
            polynomial = identity - ri * rj
        return torch.exp(-0.5 * r2) * polynomial


class CurlFreeRBFKernel(_ConstrainedVectorRBF):
    """Unit-variance covariance of the gradient of a scalar RBF GP."""


class DivergenceFreeRBFKernel(_ConstrainedVectorRBF):
    """Unit-variance covariance of a solenoidal RBF vector GP."""

    divergence_free = True
