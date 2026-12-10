"""Physical feature, finite symmetry and local-lengthscale covariance modules."""

from collections.abc import Callable

import torch
from gpytorch.kernels import Kernel
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates
from robotorchan.physics.discrepancy import PhysicalFunction, _evaluate


class PhysicalFeatureKernel(Kernel):
    """Pull back a scalar kernel through a physical feature map.

    The map consumes physical coordinates and preserves point and batch axes.
    The base kernel operates in feature space; its lengthscales use feature units.
    """

    def __init__(
        self,
        base_kernel: Kernel,
        feature_map: Callable[[Tensor], Tensor],
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__(batch_shape=base_kernel.batch_shape)
        self.base_kernel = base_kernel
        self.feature_map = feature_map
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def _features(self, x: Tensor) -> Tensor:
        value = self.feature_map(self.coordinates.to_physical_inputs(x))
        if (
            not isinstance(value, Tensor)
            or value.ndim != x.ndim
            or value.shape[:-1] != x.shape[:-1]
            or value.shape[-1] == 0
        ):
            raise ValueError("Feature map must preserve point and batch axes.")
        if value.dtype != x.dtype or value.device != x.device:
            raise ValueError("Feature map must preserve dtype and device.")
        if not torch.isfinite(value).all():
            raise ValueError("Physical features must be finite.")
        return value

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Physical features require the full input vector.")
        return self.base_kernel(self._features(x1), self._features(x2), diag=diag, **params)


def _validate_group(matrices: Tensor) -> Tensor:
    """Validate and copy a finite orthogonal group in its supplied precision."""
    if (
        matrices.ndim != 3
        or matrices.shape[0] == 0
        or matrices.shape[1] == 0
        or matrices.shape[1] != matrices.shape[2]
        or not matrices.is_floating_point()
        or not torch.isfinite(matrices).all()
    ):
        raise ValueError("Expected finite floating group matrices (g, d, d).")
    matrices = matrices.detach().clone()
    eye = torch.eye(matrices.shape[-1], dtype=matrices.dtype, device=matrices.device)
    tol = 1e-5 if matrices.dtype == torch.float32 else 1e-8
    if not torch.allclose(matrices @ matrices.transpose(-1, -2), eye, atol=tol, rtol=0):
        raise ValueError("Group matrices must be orthogonal.")
    if not ((matrices - eye).abs().amax(dim=(-2, -1)) <= tol).any():
        raise ValueError("Group must contain the identity.")
    distances = (matrices[:, None] - matrices[None, :]).abs().amax(dim=(-2, -1))
    if (distances <= tol).sum(dim=-1).ne(1).any():
        raise ValueError("Group matrices must be distinct.")
    for matrix in matrices:
        products = matrix @ matrices
        distances = (products[:, None] - matrices[None, :]).abs().amax(dim=(-2, -1))
        if not (distances <= tol).any(dim=-1).all():
            raise ValueError("Group matrices must be closed under multiplication.")
    return matrices


class FiniteGroupInvariantKernel(Kernel):
    """Double-average a scalar kernel over a finite orthogonal matrix group.

    Matrices act on physical coordinates about the origin. The base kernel
    takes physical inputs. Separate invariance in both arguments follows from
    group closure, without requiring the base kernel itself to be invariant.
    """

    def __init__(
        self,
        base_kernel: Kernel,
        matrices: Tensor,
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__(batch_shape=base_kernel.batch_shape)
        matrices = _validate_group(matrices)
        self.register_buffer("matrices", matrices)
        self.base_kernel = base_kernel
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Group actions require the full input vector.")
        u1 = self.coordinates.to_physical_inputs(x1)
        u2 = self.coordinates.to_physical_inputs(x2)
        if u1.shape[-1] != self.matrices.shape[-1] or u2.shape[-1] != self.matrices.shape[-1]:
            raise ValueError("Group and input dimensions differ.")
        result = None
        for a in self.matrices.to(u1):
            for b in self.matrices.to(u2):
                value = self.base_kernel(u1 @ a.T, u2 @ b.T, diag=diag, **params)
                if not diag:
                    value = value.to_dense()
                result = value if result is None else result + value
        return result / self.matrices.shape[0] ** 2


class PhysicalGibbsKernel(Kernel):
    """Isotropic local-lengthscale Gibbs covariance in physical coordinates.

    The lengthscale callable returns one strictly positive physical length
    per point. Coordinates must have commensurate units or be nondimensional.
    Unit marginal variance can be rescaled with the ordinary ScaleKernel.
    """

    def __init__(
        self,
        local_lengthscale: PhysicalFunction,
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__()
        self.local_lengthscale = local_lengthscale
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Local lengthscales require the full input vector.")
        u1 = self.coordinates.to_physical_inputs(x1)
        u2 = self.coordinates.to_physical_inputs(x2)
        l1 = _evaluate(self.local_lengthscale, u1)
        l2 = _evaluate(self.local_lengthscale, u2)
        if (l1 <= 0).any() or (l2 <= 0).any():
            raise ValueError("Local lengthscales must be strictly positive.")
        if diag:
            distance = (u1 - u2).square().sum(dim=-1)
        else:
            distance = (u1.unsqueeze(-2) - u2.unsqueeze(-3)).square().sum(dim=-1)
            l1, l2 = l1.unsqueeze(-1), l2.unsqueeze(-2)
        denom = l1.square() + l2.square()
        prefactor = (2 * l1 * l2 / denom).pow(u1.shape[-1] / 2)
        return prefactor * torch.exp(-distance / denom)
