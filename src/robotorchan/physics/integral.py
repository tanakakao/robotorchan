"""Quadrature and signed balance observations of a scalar field."""

import torch
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates
from robotorchan.physics.differential import differential_inputs, extend_differential_inputs
from robotorchan.physics.equations import local_operator_targets
from robotorchan.physics.operators import linear_operator_inputs


def pad_operator_inputs(x: Tensor, *, feature_dim: int, terms: int) -> Tensor:
    """Pad packed operator rows with valid zero-weight copies of their first term."""
    if type(feature_dim) is not int or feature_dim < 1 or type(terms) is not int or terms < 1:
        raise ValueError("feature_dim and terms must be positive integers.")
    width = feature_dim + 1
    if x.ndim < 2 or x.shape[-1] % width or x.shape[-1] == 0:
        raise ValueError("Invalid packed operator width.")
    packed = x.unflatten(-1, (-1, width))
    current = packed.shape[-2]
    if terms < current:
        raise ValueError("Cannot truncate operator terms.")
    points, weights = packed[..., :-1], packed[..., -1]
    padding = terms - current
    if padding:
        extra = points[..., :1, :].expand(*points.shape[:-2], padding, feature_dim)
        points = torch.cat([points, extra], dim=-2)
        weights = torch.cat([weights, weights.new_zeros((*weights.shape[:-1], padding))], dim=-1)
    return linear_operator_inputs(points, weights)


def quadrature_operator_inputs(
    nodes: Tensor,
    weights: Tensor,
    *,
    directions: Tensor | None = None,
    terms: int | None = None,
) -> Tensor:
    """Pack value integrals or directional flux integrals using physical weights.

    Nodes have shape (..., n, q, d) in model coordinates, weights (..., n, q)
    in physical integration units. Directions, if given, have the node shape
    and are physical vectors, including any signed flux coefficient.
    Each of n observations has its own quadrature rule.
    """
    if nodes.ndim < 3 or min(nodes.shape[-3:]) < 1:
        raise ValueError("Expected nodes (..., n, q, d).")
    d = nodes.shape[-1]
    if directions is None:
        rows = differential_inputs(nodes, 0)
    else:
        if directions.shape != nodes.shape:
            raise ValueError("Flux directions must match nodes.")
        rows = differential_inputs(nodes, 1, directions)
    points = extend_differential_inputs(rows, d)
    packed = linear_operator_inputs(points, weights)
    if terms is not None:
        packed = pad_operator_inputs(packed, feature_dim=3 * d + 1, terms=terms)
    return packed


def trapezoid_weights(nodes: Tensor) -> Tensor:
    """Return trapezoidal weights for strictly increasing physical 1D nodes."""
    if nodes.ndim < 1 or nodes.shape[-1] < 2 or not nodes.is_floating_point():
        raise ValueError("Expected at least two floating physical nodes.")
    gaps = nodes[..., 1:] - nodes[..., :-1]
    if not torch.isfinite(nodes).all() or (gaps <= 0).any():
        raise ValueError("Physical nodes must be finite and strictly increasing.")
    return torch.cat([gaps[..., :1], gaps[..., :-1] + gaps[..., 1:], gaps[..., -1:]], -1) / 2


def combine_operator_inputs(
    inputs: tuple[Tensor, ...], coefficients: Tensor, *, feature_dim: int
) -> Tensor:
    """Combine packed rows into one signed balance observation, not independent data."""
    if not inputs or type(feature_dim) is not int or feature_dim < 1:
        raise ValueError("Expected operators and a positive feature_dim.")
    first = inputs[0]
    if coefficients.shape != (*first.shape[:-1], len(inputs)):
        raise ValueError("Balance coefficients must match observations and operators.")
    if coefficients.dtype != first.dtype or coefficients.device != first.device:
        raise ValueError("Balance coefficients must match input dtype and device.")
    points, weights = [], []
    for i, row in enumerate(inputs):
        if (
            row.shape[:-1] != first.shape[:-1]
            or row.dtype != first.dtype
            or row.device != first.device
            or row.shape[-1] == 0
            or row.shape[-1] % (feature_dim + 1)
        ):
            raise ValueError("Incompatible operator rows.")
        packed = row.unflatten(-1, (-1, feature_dim + 1))
        points.append(packed[..., :-1])
        weights.append(packed[..., -1] * coefficients[..., i, None])
    return linear_operator_inputs(torch.cat(points, dim=-2), torch.cat(weights, dim=-1))


def quadrature_operator_targets(
    y: Tensor,
    weights: Tensor,
    coordinates: AffinePhysicsCoordinates,
    *,
    flux: bool = False,
    variance: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Scale an integral target; constants contribute only to value integrals."""
    if weights.ndim != y.ndim or weights.shape[:-1] != y.shape[:-1]:
        raise ValueError("Quadrature weights must match the target observation shape.")
    if not torch.isfinite(weights).all():
        raise ValueError("Quadrature weights must be finite.")
    coefficient = 0.0 if flux else weights.sum(dim=-1)
    return local_operator_targets(y, coefficient, coordinates, variance)
