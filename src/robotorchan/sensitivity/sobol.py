"""Variance-based Sobol indices using a joint pick-freeze design."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor
from torch.distributions import Distribution, Independent, Normal, Uniform

from robotorchan.sensitivity.local import _evaluate
from robotorchan.uq.propagation import _inverse, _unit_samples


@dataclass(frozen=True)
class SobolResult:
    """First-order and total-effect estimates, without clipping."""

    first_order: Tensor
    total_order: Tensor
    variance: Tensor
    n_samples: int
    n_evaluations: int


def _independent_marginals(law: Distribution | Sequence[Distribution]) -> list[Distribution]:
    if isinstance(law, Independent):
        base = law.base_dist
        if (
            not isinstance(base, (Normal, Uniform))
            or len(base.batch_shape) != 1
            or law.reinterpreted_batch_ndims != 1
        ):
            raise ValueError("Sobol indices require independent Normal or Uniform marginals.")
        if isinstance(base, Normal):
            marginals = [Normal(a, b) for a, b in zip(base.loc, base.scale, strict=True)]
        else:
            marginals = [Uniform(a, b) for a, b in zip(base.low, base.high, strict=True)]
    elif isinstance(law, Distribution):
        marginals = [law]
    else:
        marginals = list(law)
    if not marginals or any(
        not isinstance(m, (Normal, Uniform)) or m.batch_shape or m.event_shape for m in marginals
    ):
        raise ValueError("Sobol indices require independent scalar Normal or Uniform marginals.")
    reference = marginals[0].mean
    if any(
        m.mean.dtype != reference.dtype or m.mean.device != reference.device for m in marginals
    ):
        raise ValueError("Input marginals must share dtype and device.")
    return marginals


def _sobol_design(
    input_distribution: Distribution | Sequence[Distribution],
    n_samples: int,
    method: str,
    seed: int | None,
) -> tuple[Tensor, Tensor]:
    if n_samples < 2:
        raise ValueError("n_samples must be at least two.")
    if method not in {"mc", "qmc"}:
        raise ValueError("method must be 'mc' or 'qmc'.")
    marginals = _independent_marginals(input_distribution)
    d = len(marginals)
    # One 2d-dimensional design, rather than two correlated d-dimensional nets.
    u = _unit_samples(n_samples, 2 * d, marginals[0].mean, method, seed)
    a = torch.stack([_inverse(m, u[:, i]) for i, m in enumerate(marginals)], dim=-1)
    b = torch.stack([_inverse(m, u[:, d + i]) for i, m in enumerate(marginals)], dim=-1)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Input samples must be finite.")
    return a, b


def _pick_freeze(a: Tensor, b: Tensor, i: int) -> Tensor:
    mixed = a.clone()
    mixed[:, i] = b[:, i]
    return mixed


def _sobol_estimates(a: Tensor, b: Tensor, mixed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Saltelli first-order and Jansen total-effect estimates along the last axis."""
    variance = torch.cat([a, b], dim=-1).var(dim=-1, unbiased=False)
    if not torch.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Sobol indices require positive finite response variance.")
    center = torch.cat([a, b], dim=-1).mean(dim=-1, keepdim=True)
    first = ((b - center).unsqueeze(-2) * (mixed - a.unsqueeze(-2))).mean(dim=-1)
    total = (mixed - a.unsqueeze(-2)).square().mean(dim=-1) * 0.5
    first = first / variance.unsqueeze(-1)
    total = total / variance.unsqueeze(-1)
    if not torch.isfinite(first).all() or not torch.isfinite(total).all():
        raise ValueError("Sobol estimates must be finite.")
    return first, total, variance


def sobol_indices(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution],
    n_samples: int = 4096,
    *,
    method: str = "qmc",
    seed: int | None = None,
    output_index: int | None = None,
    batch_size: int = 256,
) -> SobolResult:
    """Estimate first-order and total-effect indices for independent inputs.

    Uses Saltelli's first-order and Jansen's total-effect estimators.
    GP analysis targets the posterior mean, not the random posterior path.
    No clipping or normalization of finite-sample estimates is performed.
    """
    if isinstance(model, Model) and model.training:
        raise ValueError("Set the fitted model to evaluation mode before sensitivity analysis.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    a, b = _sobol_design(input_distribution, n_samples, method, seed)

    def evaluate(x: Tensor) -> Tensor:
        with torch.no_grad():
            return torch.cat(
                [_evaluate(model, chunk, output_index) for chunk in x.split(batch_size)]
            )

    ya, yb = evaluate(a), evaluate(b)
    mixed = torch.stack([evaluate(_pick_freeze(a, b, i)) for i in range(a.shape[1])])
    first, total, variance = _sobol_estimates(ya, yb, mixed)
    return SobolResult(first, total, variance, n_samples, n_samples * (a.shape[1] + 2))
