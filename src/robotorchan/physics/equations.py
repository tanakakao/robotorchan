"""Local scalar linear differential equations and boundary observations."""

import torch
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates
from robotorchan.physics.differential import (
    differential_inputs,
    extend_differential_inputs,
    mixed_derivative_inputs,
)
from robotorchan.physics.operators import linear_operator_inputs


def _coefficient(x: Tensor, value: float | Tensor, shape: tuple[int, ...]) -> Tensor:
    value = torch.as_tensor(value, dtype=x.dtype, device=x.device)
    try:
        return torch.broadcast_to(value, shape)
    except RuntimeError as error:
        raise ValueError("Coefficient shape does not match spatial inputs.") from error


def local_operator_inputs(
    x: Tensor,
    *,
    value: float | Tensor = 0.0,
    gradient: Tensor | None = None,
    hessian: Tensor | None = None,
) -> Tensor:
    """Encode c*f + b^T grad(f) + sum_ij A_ij Hessian(f)_ij.

    Coefficients are physical, non-divergence form, and may vary by point.
    All rows use the same layout of 1+d+d*(d+1)/2 terms.
    The off-diagonal coefficients of A are summed, not averaged.
    Spatial inputs are already in model coordinates.
    """
    if x.ndim < 2 or not x.is_floating_point() or x.shape[-1] < 1:
        raise ValueError("Expected floating spatial inputs (..., n, d).")
    d = x.shape[-1]
    c = _coefficient(x, value, x.shape[:-1])
    b = _coefficient(x, 0.0 if gradient is None else gradient, x.shape)
    a = _coefficient(x, 0.0 if hessian is None else hessian, (*x.shape, d))
    axes = torch.eye(d, dtype=x.dtype, device=x.device)
    points = [extend_differential_inputs(differential_inputs(x, 0), d)]
    weights = [c]
    for i in range(d):
        row = differential_inputs(x, 1, axes[i])
        points.append(extend_differential_inputs(row, d))
        weights.append(b[..., i])
    for i in range(d):
        for j in range(i, d):
            points.append(mixed_derivative_inputs(x, axes[i], axes[j]))
            coefficient = a[..., i, j]
            if i != j:
                coefficient = coefficient + a[..., j, i]
            weights.append(coefficient)
    return linear_operator_inputs(torch.stack(points, dim=-2), torch.stack(weights, dim=-1))


def robin_operator_inputs(
    x: Tensor,
    normal: Tensor,
    *,
    alpha: float | Tensor = 1.0,
    beta: float | Tensor = 1.0,
) -> Tensor:
    """Encode alpha*f + beta*normal^T grad(f) in the local operator layout.

    Normals must be unit vectors in physical coordinates, including their sign.
    Set beta=0 for Dirichlet or alpha=0 for Neumann conditions.
    """
    n = _coefficient(x, normal, x.shape)
    if not torch.isfinite(n).all() or not torch.allclose(
        n.norm(dim=-1), torch.ones_like(n[..., 0])
    ):
        raise ValueError("Boundary normals must be finite physical unit vectors.")
    b = _coefficient(x, beta, x.shape[:-1])
    return local_operator_inputs(x, value=alpha, gradient=b.unsqueeze(-1) * n)


def local_operator_targets(
    y: Tensor,
    value_coefficient: float | Tensor,
    coordinates: AffinePhysicsCoordinates,
    variance: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Convert physical local operator targets and noise to model response units."""
    if y.ndim < 2 or y.shape[-1] != 1 or not y.is_floating_point():
        raise ValueError("Expected floating scalar targets (..., n, 1).")
    c = _coefficient(y, value_coefficient, y.shape[:-1]).unsqueeze(-1)
    if not torch.isfinite(y).all() or not torch.isfinite(c).all():
        raise ValueError("Targets and coefficients must be finite.")
    scale = coordinates.output_scale.to(y)
    target = (y - coordinates.output_offset.to(y) * c) / scale
    if variance is None:
        return target, None
    if variance.shape != y.shape or variance.dtype != y.dtype or variance.device != y.device:
        raise ValueError("Variance must match target shape, dtype and device.")
    if not torch.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Variance must be finite and positive.")
    return target, variance / scale.square()
