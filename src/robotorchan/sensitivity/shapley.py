"""Variance-based Shapley effects with conditional input sampling."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor
from torch.distributions import Distribution, MultivariateNormal, Normal

from robotorchan.sensitivity.local import _evaluate
from robotorchan.sensitivity.sobol import _independent_marginals, _sobol_design
from robotorchan.uq.propagation import _inverse, _unit_samples


@dataclass(frozen=True)
class ShapleyResult:
    """Normalized effects and coalition values in binary mask order."""

    effects: Tensor
    coalition_values: Tensor
    variance: Tensor
    n_samples: int
    n_evaluations: int


def _conditional_gaussian(
    law: MultivariateNormal, a: Tensor, z: Tensor, fixed: list[int], free: list[int]
) -> Tensor:
    # Reorder and factor the joint covariance; the trailing Cholesky block
    # is a factor of the conditional covariance (without a Schur subtraction).
    order = fixed + free
    k = len(fixed)
    factor = torch.linalg.cholesky(law.covariance_matrix[order][:, order])
    centered = (a[:, fixed] - law.loc[fixed]).mT
    conditional_z = torch.linalg.solve_triangular(factor[:k, :k], centered, upper=False).mT
    conditional = a.clone()
    conditional[:, free] = (
        law.loc[free] + conditional_z @ factor[k:, :k].mT + z[:, free] @ factor[k:, k:].mT
    )
    return conditional


def shapley_effects(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution],
    n_samples: int = 4096,
    *,
    method: str = "qmc",
    seed: int | None = None,
    output_index: int | None = None,
    batch_size: int = 256,
    max_evaluations: int = 1_048_576,
) -> ShapleyResult:
    """Allocate response variance among inputs, including correlated Gaussians.

    The coalition worth is Var(E[Y | X_S]) / Var(Y). Conditional pick-freeze
    samples share X_S and independently redraw the other coordinates given X_S.
    All subsets are enumerated, costing N * 2**d model evaluations. Estimated
    effects sum to one but may be negative due to integration error; no clipping
    is performed. BoTorch models target the posterior mean, not sampled paths.
    """
    if isinstance(model, Model) and model.training:
        raise ValueError("Set the fitted model to evaluation mode before sensitivity analysis.")
    if n_samples < 2 or batch_size < 1 or max_evaluations < 1:
        raise ValueError("Require at least two samples and positive evaluation and batch budgets.")
    if method not in {"mc", "qmc"}:
        raise ValueError("method must be 'mc' or 'qmc'.")
    law = input_distribution
    if isinstance(law, MultivariateNormal):
        if law.batch_shape:
            raise ValueError("Expected an unbatched multivariate normal input law.")
        d = law.event_shape[0]
    else:
        d = len(_independent_marginals(law))
    if d < 1 or d >= max_evaluations.bit_length():
        raise ValueError("Shapley design exceeds max_evaluations.")
    n_coalitions = 1 << d
    n_evaluations = n_samples * n_coalitions
    if n_evaluations > max_evaluations:
        raise ValueError("Shapley design exceeds max_evaluations; reduce dimension or samples.")

    if isinstance(law, MultivariateNormal):
        u = _unit_samples(n_samples, 2 * d, law.loc, method, seed)
        standard = Normal(torch.zeros_like(law.loc), torch.ones_like(law.loc))
        za, zb = _inverse(standard, u[:, :d]), _inverse(standard, u[:, d:])
        a = law.loc + za @ law.scale_tril.mT
        b = law.loc + zb @ law.scale_tril.mT
    else:
        a, b = _sobol_design(law, n_samples, method, seed)

    def evaluate(x: Tensor) -> Tensor:
        if not torch.isfinite(x).all():
            raise ValueError("Input samples must be finite.")
        with torch.no_grad():
            return torch.cat(
                [_evaluate(model, chunk, output_index) for chunk in x.split(batch_size)]
            )

    ya, yb = evaluate(a), evaluate(b)
    variance = torch.cat([ya, yb]).var(unbiased=False)
    if not torch.isfinite(variance) or variance <= 0:
        raise ValueError("Shapley effects require positive finite response variance.")
    values = ya.new_zeros(n_coalitions)
    values[-1] = 1
    for mask in range(1, n_coalitions - 1):
        fixed = [i for i in range(d) if mask & (1 << i)]
        free = [i for i in range(d) if not mask & (1 << i)]
        if isinstance(law, MultivariateNormal):
            conditional = _conditional_gaussian(law, a, zb, fixed, free)
        else:
            conditional = a.clone()
            conditional[:, free] = b[:, free]
        values[mask] = 1 - (ya - evaluate(conditional)).square().mean() / (2 * variance)

    effects = ya.new_zeros(d)
    for i in range(d):
        bit = 1 << i
        for mask in range(n_coalitions):
            if not mask & bit:
                weight = 1 / (d * math.comb(d - 1, mask.bit_count()))
                effects[i] += weight * (values[mask | bit] - values[mask])
    if not torch.isfinite(effects).all():
        raise ValueError("Shapley effects must be finite.")
    return ShapleyResult(effects, values, variance, n_samples, n_evaluations)
