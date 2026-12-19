"""Tensor-product Gaussian quadrature for explicit continuous input laws."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor
from torch.distributions import Distribution, Independent, MultivariateNormal, Normal, Uniform

from robotorchan.uq.propagation import PropagationResult, propagate_uncertainty


@dataclass(frozen=True)
class QuadratureRule:
    """Weighted nodes and affine mapping from independent reference variables.

    Normal coordinates use standard normal reference variables, and uniform
    coordinates use Uniform(-1, 1). Correlated normals use a Cholesky map.
    """

    inputs: Tensor
    weights: Tensor
    standard_nodes: Tensor
    location: Tensor
    scale_tril: Tensor
    families: tuple[str, ...]


def _reference_law(
    law: Distribution | Sequence[Distribution],
) -> tuple[Tensor, Tensor, tuple[str, ...]]:
    if isinstance(law, MultivariateNormal):
        if law.batch_shape:
            raise ValueError("Expected an unbatched multivariate normal input law.")
        return law.loc, law.scale_tril, ("normal",) * law.event_shape[0]
    if isinstance(law, Independent):
        base = law.base_dist
        if (
            not isinstance(base, (Normal, Uniform))
            or len(base.batch_shape) != 1
            or law.reinterpreted_batch_ndims != 1
        ):
            raise ValueError("Expected independent Normal or Uniform coordinates.")
        if isinstance(base, Normal):
            return base.loc, torch.diag(base.scale), ("normal",) * len(base.loc)
        location = (base.low + base.high) / 2
        return location, torch.diag((base.high - base.low) / 2), ("uniform",) * len(location)
    marginals = [law] if isinstance(law, Distribution) else list(law)
    if not marginals or any(
        not isinstance(m, (Normal, Uniform)) or m.batch_shape or m.event_shape for m in marginals
    ):
        raise ValueError("Expected scalar Normal or Uniform marginals.")
    reference = marginals[0].mean
    if any(m.mean.dtype != reference.dtype or m.mean.device != reference.device for m in marginals):
        raise ValueError("Input marginals must share dtype and device.")
    location = torch.stack([m.mean for m in marginals])
    scales = torch.stack(
        [m.scale if isinstance(m, Normal) else (m.high - m.low) / 2 for m in marginals]
    )
    families = tuple("normal" if isinstance(m, Normal) else "uniform" for m in marginals)
    return location, torch.diag(scales), families


def _gaussian_rule(order: int, family: str, reference: Tensor) -> tuple[Tensor, Tensor]:
    # Golub-Welsch for the probability-normalized orthogonal polynomial measures.
    k = torch.arange(1, order, dtype=torch.float64, device=reference.device)
    off_diagonal = k.sqrt() if family == "normal" else k / (4 * k.square() - 1).sqrt()
    jacobi = torch.diag(off_diagonal, diagonal=1) + torch.diag(off_diagonal, diagonal=-1)
    nodes, eigenvectors = torch.linalg.eigh(jacobi)
    weights = eigenvectors[0].square()
    return nodes.to(reference), weights.to(reference)


def quadrature_rule(
    input_distribution: Distribution | Sequence[Distribution],
    order: int = 8,
    *,
    max_nodes: int = 65_536,
) -> QuadratureRule:
    """Construct a tensor-product Gauss-Hermite / Gauss-Legendre probability rule.

    Each coordinate integrates polynomials through degree 2*order-1 exactly
    in arithmetic without rounding. The rule has order**d nodes; it is intended
    for low-dimensional laws. No input distribution is inferred from a model.
    """
    if order < 2 or max_nodes < 2:
        raise ValueError("order and max_nodes must be at least two.")
    loc, scale, families = _reference_law(input_distribution)
    d = len(families)
    if d < 1 or loc.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected at least one float32 or float64 input coordinate.")
    if not torch.isfinite(loc).all() or not torch.isfinite(scale).all():
        raise ValueError("Input law parameters must be finite.")
    if (scale.diag() <= 0).any():
        raise ValueError("Input law scales must be positive.")
    if d >= max_nodes.bit_length() or order**d > max_nodes:
        raise ValueError("Quadrature design exceeds max_nodes; reduce order or dimension.")
    with torch.no_grad():
        rules = [_gaussian_rule(order, family, loc) for family in families]
        node_grids = torch.meshgrid(*(rule[0] for rule in rules), indexing="ij")
        weight_grids = torch.meshgrid(*(rule[1] for rule in rules), indexing="ij")
        standard = torch.stack([grid.reshape(-1) for grid in node_grids], dim=-1)
        weights = torch.stack([grid.reshape(-1) for grid in weight_grids]).prod(dim=0)
        weights = weights / weights.sum()
        inputs = loc + standard @ scale.mT
        if not torch.isfinite(inputs).all() or not torch.isfinite(weights).all():
            raise ValueError("Quadrature nodes and weights must be finite.")
        return QuadratureRule(inputs, weights, standard, loc.detach(), scale.detach(), families)


def quadrature_propagate(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution],
    order: int = 8,
    *,
    max_nodes: int = 65_536,
    output_index: int | None = None,
    batch_size: int = 256,
    include_model_uncertainty: bool = False,
    observation_noise: bool = False,
    quantile_levels: Sequence[float] | None = None,
) -> PropagationResult:
    """Propagate through the existing weighted-scenario moment and quantile API."""
    rule = quadrature_rule(input_distribution, order, max_nodes=max_nodes)
    return propagate_uncertainty(
        model,
        rule.inputs,
        weights=rule.weights,
        output_index=output_index,
        batch_size=batch_size,
        include_model_uncertainty=include_model_uncertainty,
        observation_noise=observation_noise,
        quantile_levels=quantile_levels,
    )
