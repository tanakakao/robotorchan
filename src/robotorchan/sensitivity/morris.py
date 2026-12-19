"""Morris elementary effects on a normalized grid mapped to physical bounds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor

from robotorchan.sensitivity.local import _evaluate


@dataclass(frozen=True)
class MorrisResult:
    """Elementary effects and their signed, absolute and dispersion summaries."""

    mu: Tensor
    mu_star: Tensor
    sigma: Tensor
    elementary_effects: Tensor
    n_trajectories: int
    n_evaluations: int


def morris_indices(
    model: Model | Callable[[Tensor], Tensor],
    bounds: Tensor,
    n_trajectories: int = 32,
    *,
    num_levels: int = 4,
    seed: int | None = None,
    output_index: int | None = None,
    batch_size: int = 256,
) -> MorrisResult:
    """Screen continuous independent uniform inputs with randomized OAT trajectories.

    Bounds have shape [2, d]. Effects are measured per unit normalized
    coordinate, so a linear effect equals its physical slope times its range.
    No gradient, clipping, or trajectory optimization is used.
    """
    if (
        bounds.ndim != 2
        or bounds.shape[0] != 2
        or bounds.shape[1] < 1
        or not bounds.is_floating_point()
        or not torch.isfinite(bounds).all()
        or not (bounds[1] > bounds[0]).all()
    ):
        raise ValueError("Expected finite increasing bounds of shape [2, d].")
    if num_levels < 4 or num_levels % 2:
        raise ValueError("num_levels must be even and at least four.")
    if n_trajectories < 2 or batch_size < 1:
        raise ValueError("At least two trajectories and positive batch_size are required.")
    if isinstance(model, Model) and model.training:
        raise ValueError("Set the fitted model to evaluation mode before sensitivity analysis.")
    d = bounds.shape[1]
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    jump = num_levels // 2
    delta = jump / (num_levels - 1)
    trajectories = []
    permutations = []
    signs = []
    for _ in range(n_trajectories):
        order = torch.randperm(d, generator=generator)
        sign = 2 * torch.randint(2, (d,), generator=generator) - 1
        low = torch.randint(num_levels - jump, (d,), generator=generator)
        point = low + (sign < 0).to(low.dtype) * jump
        points = [point.clone()]
        for i in order.tolist():
            point[i] += sign[i] * jump
            points.append(point.clone())
        trajectories.append(torch.stack(points))
        permutations.append(order)
        signs.append(sign[order])
    grid = torch.stack(trajectories).to(bounds) / (num_levels - 1)
    physical = bounds[0] + (bounds[1] - bounds[0]) * grid
    with torch.no_grad():
        values = torch.cat(
            [_evaluate(model, x, output_index) for x in physical.flatten(0, 1).split(batch_size)]
        ).reshape(n_trajectories, d + 1)
    signed = torch.stack(signs).to(values)
    order = torch.stack(permutations).to(device=values.device)
    effects = torch.empty_like(signed).scatter_(1, order, values.diff(dim=1) / (delta * signed))
    if not torch.isfinite(effects).all():
        raise ValueError("Elementary effects must be finite.")
    return MorrisResult(
        mu=effects.mean(dim=0),
        mu_star=effects.abs().mean(dim=0),
        sigma=effects.std(dim=0, unbiased=True),
        elementary_effects=effects,
        n_trajectories=n_trajectories,
        n_evaluations=n_trajectories * (d + 1),
    )
