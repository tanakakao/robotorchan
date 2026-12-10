"""Nonstationary Gaussian covariance with local anisotropic scales."""

from collections.abc import Callable

import torch
from gpytorch.kernels import Kernel
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates


class PhysicalAnisotropicKernel(Kernel):
    """Paciorek-Schervish Gaussian covariance from local Cholesky factors.

    The callback returns (..., n, d, d) lower triangular factors with
    positive diagonal, in physical input units. S=L L^T is the local
    squared lengthscale matrix. Covariance has unit marginal variance.
    """

    def __init__(
        self,
        local_factor: Callable[[Tensor], Tensor],
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__()
        self.local_factor = local_factor
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def _scale(self, u: Tensor) -> tuple[Tensor, Tensor]:
        factor = self.local_factor(u)
        expected = (*u.shape, u.shape[-1])
        if not isinstance(factor, Tensor) or factor.shape != expected:
            raise ValueError("Local factors must have shape (..., n, d, d).")
        if factor.dtype != u.dtype or factor.device != u.device:
            raise ValueError("Local factors must preserve dtype and device.")
        diagonal = factor.diagonal(dim1=-2, dim2=-1)
        if (
            not torch.isfinite(factor).all()
            or (diagonal <= 0).any()
            or (factor != factor.tril()).any()
        ):
            raise ValueError("Local factors must be finite lower triangular with positive diagonal.")
        return factor @ factor.transpose(-1, -2), 2 * diagonal.log().sum(dim=-1)

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Anisotropic scales require the full input vector.")
        u1 = self.coordinates.to_physical_inputs(x1)
        u2 = self.coordinates.to_physical_inputs(x2)
        s1, logdet1 = self._scale(u1)
        s2, logdet2 = self._scale(u2)
        if diag:
            diff = u1 - u2
        else:
            diff = u1.unsqueeze(-2) - u2.unsqueeze(-3)
            s1, s2 = s1.unsqueeze(-3), s2.unsqueeze(-4)
            logdet1, logdet2 = logdet1.unsqueeze(-1), logdet2.unsqueeze(-2)
        average = (s1 + s2) * 0.5
        chol = torch.linalg.cholesky(average)
        logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
        whitened = torch.linalg.solve_triangular(chol, diff.unsqueeze(-1), upper=False)
        distance = whitened.squeeze(-1).square().sum(dim=-1)
        return torch.exp(0.25 * (logdet1 + logdet2) - 0.5 * logdet - 0.5 * distance)
