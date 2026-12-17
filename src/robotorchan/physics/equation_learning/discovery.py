"""Finite candidate-library equation discovery using PyTorch linear algebra."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement

import torch
from torch import Tensor, nn

from robotorchan.physics.parameters import PhysicalParameter
from robotorchan.physics.symbolic import SymbolicPhysicalLaw


class EquationLibrary(nn.Module):
    """Ordered scalar candidate expressions evaluated in physical coordinates."""

    def __init__(self, variables: Sequence[str], expressions: Sequence[str]) -> None:
        super().__init__()
        self.variables = tuple(variables)
        self.expressions = tuple(expressions)
        if not self.expressions or len(set(self.expressions)) != len(self.expressions):
            raise ValueError("Require distinct candidate expressions.")
        self.terms = nn.ModuleList(
            [SymbolicPhysicalLaw(term, self.variables) for term in self.expressions]
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.stack([term(x) for term in self.terms], dim=-1)


def polynomial_equation_library(
    variables: Sequence[str], *, degree: int = 2, include_bias: bool = True
) -> EquationLibrary:
    """Generate monomials including interaction terms, in ascending total degree."""
    variables = tuple(variables)
    if not variables or type(degree) is not int or degree < 1:
        raise ValueError("Require variables and a positive integer degree.")
    count = math.comb(len(variables) + degree, degree) - int(not include_bias)
    if count > 512:
        raise ValueError("Polynomial library exceeds 512 candidates.")
    expressions = ["1"] if include_bias else []
    for order in range(1, degree + 1):
        expressions.extend(
            "*".join(term) for term in combinations_with_replacement(variables, order)
        )
    return EquationLibrary(variables, expressions)


@dataclass(frozen=True)
class SparseEquationResult:
    """Coefficients in physical units, with output-specific active support."""

    variables: tuple[str, ...]
    expressions: tuple[str, ...]
    coefficients: Tensor
    support: Tensor
    column_scale: Tensor
    residual_rmse: Tensor
    iterations: int
    converged: bool

    def to_law(self, output: int = 0, *, trainable: bool = False) -> SymbolicPhysicalLaw:
        """Convert one fitted output to a differentiable physical law."""
        if type(output) is not int or not 0 <= output < self.coefficients.shape[1]:
            raise ValueError("Output index is outside fitted equations.")
        terms = []
        parameters = {}
        for j, expression in enumerate(self.expressions):
            if self.support[j, output]:
                name = f"coef_{j}"
                while name in self.variables:
                    name += "_"
                terms.append(f"{name}*({expression})")
                parameters[name] = PhysicalParameter(
                    self.coefficients[j, output].detach().clone(), trainable=trainable
                )
        law = SymbolicPhysicalLaw(
            "+".join(terms) if terms else "0", self.variables, parameters=parameters
        )
        return law.to(self.coefficients)


def fit_sparse_equations(
    library: EquationLibrary,
    x: Tensor,
    targets: Tensor,
    *,
    threshold: float = 0.05,
    ridge: float = 0.0,
    max_iter: int = 20,
) -> SparseEquationResult:
    """Sequential thresholded least squares with RMS column scaling.

    Targets are (n, outputs) or (n,). Threshold applies to coefficients in
    RMS-scaled feature coordinates, not physical coefficients. Ridge is
    applied to scaled coefficients using a summed squared-error objective.
    The active support shrinks monotonically and is refit per output.
    This is finite-library identification, not global symbolic search.
    """
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError("Expected a nonempty design matrix.")
    if targets.ndim == 1:
        targets = targets.unsqueeze(-1)
    if (
        targets.ndim != 2
        or targets.shape[0] != x.shape[0]
        or targets.shape[1] < 1
        or targets.dtype != x.dtype
        or targets.device != x.device
        or not torch.isfinite(targets).all()
    ):
        raise ValueError("Targets must be finite aligned observations.")
    if not math.isfinite(threshold) or threshold < 0 or not math.isfinite(ridge) or ridge < 0:
        raise ValueError("Threshold and ridge must be finite and nonnegative.")
    if type(max_iter) is not int or max_iter < 1:
        raise ValueError("Require a positive iteration limit.")
    with torch.no_grad():
        design = library(x)
        scale = design.square().mean(dim=0).sqrt()
        if not torch.isfinite(scale).all():
            raise ValueError("Nonfinite feature scales.")
        nonzero = scale > 0
        scale = torch.where(nonzero, scale, torch.ones_like(scale))
        normalized = design / scale
        support = nonzero.unsqueeze(-1).expand(-1, targets.shape[1]).clone()

        def refit(active):
            coefficients = normalized.new_zeros(active.shape)
            for output in range(active.shape[1]):
                mask = active[:, output]
                if not mask.any():
                    continue
                matrix = normalized[:, mask]
                response = targets[:, output : output + 1]
                if ridge > 0:
                    identity = torch.eye(matrix.shape[1], dtype=x.dtype, device=x.device)
                    matrix = torch.cat((matrix, math.sqrt(ridge) * identity))
                    response = torch.cat((response, response.new_zeros(identity.shape[0], 1)))
                coefficients[mask, output] = (torch.linalg.pinv(matrix) @ response).squeeze(-1)
            return coefficients

        converged = False
        iteration = 0
        for _ in range(max_iter):
            iteration += 1
            scaled = refit(support)
            updated = support & (scaled.abs() >= threshold)
            if torch.equal(updated, support):
                converged = True
                break
            support = updated
        coefficients = refit(support) / scale.unsqueeze(-1)
        residual = (design @ coefficients - targets).square().mean(dim=0).sqrt()
        if not torch.isfinite(coefficients).all() or not torch.isfinite(residual).all():
            raise ValueError("Nonfinite sparse equation fit.")
    return SparseEquationResult(
        library.variables,
        library.expressions,
        coefficients,
        support,
        scale,
        residual,
        iteration,
        converged,
    )
