"""Low-dimensional polynomial chaos expansion by orthogonal projection."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor
from torch.distributions import Distribution

from robotorchan.uq.propagation import propagate_uncertainty
from robotorchan.uq.quadrature import quadrature_rule


def _multi_indices(d: int, degree: int) -> Iterator[tuple[int, ...]]:
    if d == 1:
        yield from ((k,) for k in range(degree + 1))
    else:
        for k in range(degree + 1):
            for tail in _multi_indices(d - 1, degree - k):
                yield (k, *tail)


def _polynomials(z: Tensor, family: str, degree: int) -> list[Tensor]:
    polys = [torch.ones_like(z)]
    if degree == 0:
        return polys
    polys.append(z)
    for k in range(1, degree):
        if family == "normal":
            polys.append((z * polys[-1] - math.sqrt(k) * polys[-2]) / math.sqrt(k + 1))
        else:
            polys.append(((2 * k + 1) * z * polys[-1] - k * polys[-2]) / (k + 1))
    if family == "uniform":
        polys = [p * math.sqrt(2 * k + 1) for k, p in enumerate(polys)]
    return polys


def _basis_tables(z: Tensor, families: tuple[str, ...], degree: int) -> list[list[Tensor]]:
    return [_polynomials(z[:, i], family, degree) for i, family in enumerate(families)]


def _term(tables: list[list[Tensor]], index: tuple[int, ...]) -> Tensor:
    value = tables[0][index[0]]
    for i in range(1, len(index)):
        value = value * tables[i][index[i]]
    return value


@dataclass(frozen=True)
class PolynomialChaosResult:
    """Orthogonal expansion of a deterministic response or GP posterior mean."""

    coefficients: Tensor
    multi_indices: tuple[tuple[int, ...], ...]
    mean: Tensor
    variance: Tensor
    residual_mean_square: Tensor
    degree: int
    n_evaluations: int
    location: Tensor
    scale_tril: Tensor
    families: tuple[str, ...]

    def predict(self, X: Tensor) -> Tensor:
        """Evaluate the expansion at raw inputs of shape [n, d]."""
        if (
            X.ndim != 2
            or X.shape[1] != len(self.families)
            or X.device != self.location.device
            or X.dtype != self.location.dtype
            or not torch.isfinite(X).all()
        ):
            raise ValueError("Expected finite [n, d] inputs matching the expansion dtype/device.")
        z = torch.linalg.solve_triangular(self.scale_tril, (X - self.location).mT, upper=False).mT
        tables = _basis_tables(z, self.families, self.degree)
        prediction = self.coefficients.new_zeros(len(X))
        for coefficient, index in zip(self.coefficients, self.multi_indices, strict=True):
            prediction = prediction + coefficient * _term(tables, index).to(prediction)
        return prediction


def polynomial_chaos(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution],
    degree: int = 3,
    *,
    order: int | None = None,
    max_nodes: int = 65_536,
    max_terms: int = 1024,
    output_index: int | None = None,
    batch_size: int = 256,
) -> PolynomialChaosResult:
    """Project onto total-degree orthonormal Hermite/Legendre products.

    A tensor-product Gaussian quadrature rule approximates the coefficients.
    The coefficient of the constant polynomial is the expansion mean; the
    sum of squared nonconstant coefficients is its variance. The in-design
    residual is not a held-out error estimate. For correlated Gaussian laws,
    the basis belongs to independent whitened coordinates, not the original
    correlated features. No posterior sample uncertainty is included.
    """
    if degree < 0 or max_terms < 1:
        raise ValueError("degree must be nonnegative and max_terms positive.")
    order = max(2, degree + 1) if order is None else order
    if order < max(2, degree + 1):
        raise ValueError("order must be at least max(2, degree + 1).")
    rule = quadrature_rule(input_distribution, order, max_nodes=max_nodes)
    d = len(rule.families)
    if math.comb(d + degree, degree) > max_terms:
        raise ValueError("Polynomial basis exceeds max_terms; reduce degree or dimension.")
    indices = tuple(_multi_indices(d, degree))
    result = propagate_uncertainty(
        model, rule.inputs, weights=rule.weights, output_index=output_index, batch_size=batch_size
    )
    y = result.values
    weights = rule.weights.to(y)
    tables = _basis_tables(rule.standard_nodes, rule.families, degree)
    coefficients = []
    prediction = torch.zeros_like(y)
    for index in indices:
        basis = _term(tables, index).to(y)
        coefficient = (weights * y * basis).sum()
        coefficients.append(coefficient)
        prediction = prediction + coefficient * basis
    coefs = torch.stack(coefficients)
    residual = (weights * (prediction - y).square()).sum()
    variance = coefs[1:].square().sum()
    if not torch.isfinite(coefs).all() or not torch.isfinite(residual + variance):
        raise ValueError("Polynomial expansion coefficients and moments must be finite.")
    return PolynomialChaosResult(
        coefs,
        indices,
        coefs[0],
        variance,
        residual,
        degree,
        len(y),
        rule.location,
        rule.scale_tril,
        rule.families,
    )
