"""Value, directional and second directional derivatives of scalar RBF GPs."""

from collections.abc import Callable

import torch
from gpytorch.kernels import Kernel, RBFKernel
from gpytorch.means import Mean
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates
from robotorchan.physics.means import PhysicsMean


def differential_inputs(x: Tensor, order: int, direction: Tensor | None = None) -> Tensor:
    """Encode spatial inputs, differential order (0, 1, 2), and physical direction.

    Order two denotes repeated directional differentiation, not a Laplacian.
    A direction is not normalized: its magnitude is part of the operator.
    """
    if x.ndim < 2 or not x.is_floating_point() or x.shape[-1] == 0:
        raise ValueError("Expected floating spatial inputs (..., n, d).")
    if type(order) is not int or order not in (0, 1, 2):
        raise ValueError("Differential order must be 0, 1 or 2.")
    if order == 0:
        if direction is not None:
            raise ValueError("Value observations have no direction.")
        direction = torch.zeros_like(x)
    elif direction is None:
        raise ValueError("Derivative observations require a direction.")
    else:
        direction = direction.to(x)
        if direction.shape == x.shape[-1:]:
            direction = direction.expand_as(x)
        if direction.shape != x.shape:
            raise ValueError("Direction must match spatial inputs or be one spatial vector.")
        if not torch.isfinite(direction).all() or (direction == 0).all(dim=-1).any():
            raise ValueError("Directions must be finite and nonzero.")
    return torch.cat([x, x.new_full((*x.shape[:-1], 1), order), direction], dim=-1)


def _split(x: Tensor, spatial_dim: int) -> tuple[Tensor, Tensor, Tensor]:
    if x.shape[-1] != 2 * spatial_dim + 1:
        raise ValueError("Expected spatial coordinates, order and direction.")
    u = x[..., :spatial_dim]
    order = x[..., spatial_dim]
    direction = x[..., spatial_dim + 1 :]
    if not ((order == 0) | (order == 1) | (order == 2)).all():
        raise ValueError("Differential order must be 0, 1 or 2.")
    if not torch.isfinite(direction).all():
        raise ValueError("Directions must be finite.")
    if ((direction == 0).all(dim=-1) != (order == 0)).any():
        raise ValueError("Only value observations have zero direction.")
    return u, order, direction


class DirectionalDerivativeRBFKernel(Kernel):
    """Analytic covariance for value, first and repeated second directional rows.

    Directions are in physical coordinates; spatial inputs are in model
    coordinates. Covariances are in common standardized output units.
    Uses the native RBF lengthscale parameter and avoids full Hessian blocks.
    """

    def __init__(
        self,
        spatial_dim: int,
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__()
        if type(spatial_dim) is not int or spatial_dim < 1:
            raise ValueError("spatial_dim must be a positive integer.")
        self.spatial_dim = spatial_dim
        self.base_kernel = RBFKernel(ard_num_dims=spatial_dim)
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Directional derivatives require full spatial inputs.")
        u, p, a = _split(x1, self.spatial_dim)
        v, q, b = _split(x2, self.spatial_dim)
        scale = self.coordinates.input_scale.to(u)
        if scale.ndim and scale.numel() != self.spatial_dim:
            raise ValueError("Input scale dimension does not match.")
        length = self.base_kernel.lengthscale
        a, b = a / scale / length, b / scale / length
        u, v = u / length, v / length
        if not diag:
            u, v = u.unsqueeze(-2), v.unsqueeze(-3)
            a, b = a.unsqueeze(-2), b.unsqueeze(-3)
            p, q = p.unsqueeze(-1), q.unsqueeze(-2)
        r = u - v
        alpha = -(r * a).sum(dim=-1)
        beta = (r * b).sum(dim=-1)
        aa = a.square().sum(dim=-1)
        bb = b.square().sum(dim=-1)
        ab = (a * b).sum(dim=-1)
        a2, b2 = alpha.square() - aa, beta.square() - bb
        terms = (
            (torch.ones_like(alpha + beta), beta, b2),
            (alpha, alpha * beta + ab, alpha * b2 + 2 * ab * beta),
            (a2, a2 * beta + 2 * ab * alpha, a2 * b2 + 4 * ab * alpha * beta + 2 * ab.square()),
        )
        polynomial = torch.zeros_like(alpha + beta)
        for i, row in enumerate(terms):
            for j, term in enumerate(row):
                polynomial = torch.where((p == i) & (q == j), term, polynomial)
        return torch.exp(-0.5 * r.square().sum(dim=-1)) * polynomial


class DifferentialPhysicsMean(Mean):
    """Apply the same observation operator to a differentiable physical mean.

    By default use the original partial-index encoding. Set directional=True
    for value, first and repeated second directional observations.
    The physical function must act independently on each input row.
    """

    def __init__(
        self,
        physical_model: Callable[[Tensor], Tensor],
        *,
        spatial_dim: int,
        directional: bool = False,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__()
        if type(spatial_dim) is not int or spatial_dim < 1:
            raise ValueError("spatial_dim must be a positive integer.")
        self.spatial_dim = spatial_dim
        self.directional = directional
        self.base_mean = PhysicsMean(physical_model, coordinates=coordinates)

    def forward(self, x: Tensor) -> Tensor:
        if self.directional:
            u, order, direction = _split(x, self.spatial_dim)
        else:
            from robotorchan.physics.derivatives import derivative_inputs

            if x.shape[-1] != self.spatial_dim + 1:
                raise ValueError("Expected spatial coordinates and an observation index.")
            u = x[..., :-1]
            index = derivative_inputs(u, x[..., -1])[..., -1].long()
            order = (index != 0).long()
            direction = torch.nn.functional.one_hot(index, self.spatial_dim + 1)[..., 1:].to(x)
        if not (order != 0).any():
            return self.base_mean(u)
        retain = torch.is_grad_enabled()
        with torch.enable_grad():
            if not u.requires_grad:
                u = u.detach().requires_grad_()
            value = self.base_mean(u)
            direction = direction / self.base_mean.coordinates.input_scale.to(u)
            gradient = torch.autograd.grad(
                value.sum() + 0 * u.sum(), u, create_graph=True
            )[0]
            first = (gradient * direction).sum(dim=-1)
            result = torch.where(order == 0, value, first)
            if (order == 2).any():
                second_gradient = torch.autograd.grad(
                    first.sum() + 0 * u.sum(), u, create_graph=retain
                )[0]
                second = (second_gradient * direction).sum(dim=-1)
                result = torch.where(order == 2, second, result)
        return result if retain else result.detach()
