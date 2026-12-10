"""Exact radial and finite-group symmetry covariance modules."""

import torch
from gpytorch.kernels import Kernel
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates
from robotorchan.physics.kernels import PhysicalFeatureKernel, _validate_group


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


class FiniteGroupEquivariantKernel(Kernel):
    """Project independent scalar latent GPs onto a finite-group vector representation.

    For input actions g and output representation R(g), the projected field is
    mean_g R(g)^T Z(g u), where Z has independent identically distributed
    scalar GP components. Input rows append a discrete output component.
    The base kernel acts on physical spatial inputs.
    """

    def __init__(
        self,
        base_kernel: Kernel,
        matrices: Tensor,
        *,
        representation: Tensor | None = None,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__(batch_shape=base_kernel.batch_shape)
        matrices = _validate_group(matrices)
        if representation is None:
            representation = matrices
        if (
            representation.ndim != 3
            or representation.shape[0] != len(matrices)
            or representation.shape[1] == 0
            or representation.shape[1] != representation.shape[2]
            or representation.dtype != matrices.dtype
            or representation.device != matrices.device
            or not torch.isfinite(representation).all()
        ):
            raise ValueError("Expected matching orthogonal output representation matrices.")
        rep = representation.detach().clone()
        eye = torch.eye(rep.shape[-1], dtype=rep.dtype, device=rep.device)
        tol = 1e-5 if rep.dtype == torch.float32 else 1e-8
        if not torch.allclose(rep @ rep.transpose(-1, -2), eye, atol=tol, rtol=0):
            raise ValueError("Output representation must be orthogonal.")
        for idx, matrix in enumerate(matrices):
            products = matrix @ matrices
            distances = (products[:, None] - matrices[None, :]).abs().amax(dim=(-2, -1))
            indices = distances.argmin(dim=-1)
            if not torch.allclose(rep[idx] @ rep, rep[indices], atol=tol, rtol=0):
                raise ValueError("Output representation must preserve group multiplication.")
        self.register_buffer("matrices", matrices)
        self.register_buffer("representation", rep)
        self.base_kernel = base_kernel
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def _components(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if x.shape[-1] != self.matrices.shape[-1] + 1:
            raise ValueError("Expected spatial coordinates and one component index.")
        index = x[..., -1]
        if (
            not torch.isfinite(index).all()
            or (index != index.round()).any()
            or (index < 0).any()
            or (index >= self.representation.shape[-1]).any()
        ):
            raise ValueError("Invalid output component index.")
        return self.coordinates.to_physical_inputs(x[..., :-1]), index.long()

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Group projection requires full spatial and component coordinates.")
        u, i = self._components(x1)
        v, j = self._components(x2)
        if not diag:
            i, j = i.unsqueeze(-1), j.unsqueeze(-2)
        result = None
        for a, ra in zip(self.matrices.to(u), self.representation.to(u), strict=True):
            for b, rb in zip(self.matrices.to(v), self.representation.to(v), strict=True):
                value = self.base_kernel(u @ a.T, v @ b.T, diag=diag, **params)
                if not diag:
                    value = value.to_dense()
                weight = (ra.T @ rb)[i, j]
                term = value * weight
                result = term if result is None else result + term
        return result / len(self.matrices) ** 2
