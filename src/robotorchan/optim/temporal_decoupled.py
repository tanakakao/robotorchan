"""Time- and fidelity-fixed decoupled acquisition optimization."""

import math
from collections.abc import Mapping
from typing import Any

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.optim.decoupled import optimize_acqf_decoupled
from robotorchan.workflow.cost_budget import CostBudget


def optimize_temporal_decoupled(
    acquisition: AcquisitionFunction,
    bounds: Tensor,
    evaluation_masks: Tensor,
    *,
    decision_time: float,
    evaluation_time: float,
    time_dim: int = 0,
    fidelity_dim: int | None = None,
    fidelity_levels: Tensor | None = None,
    output_costs: Tensor,
    budget: CostBudget,
    q: int = 1,
    fixed_features: Mapping[int, float] | None = None,
    **optimizer_kwargs: Any,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Choose a shared evaluation fidelity and a mask per batch point.

    Output costs have shape [number of fidelities, number of outputs].
    Costs rank candidates using the existing decoupled optimizer convention.
    The returned cost is a prediction; optimization never charges the ledger.
    The caller must reserve costs before launching experiments.
    """
    if (
        bounds.ndim != 2
        or bounds.shape[0] != 2
        or type(time_dim) is not int
        or not 0 <= time_dim < bounds.shape[-1]
        or not math.isfinite(decision_time)
        or not math.isfinite(evaluation_time)
        or evaluation_time < decision_time
        or not bounds[0, time_dim] <= evaluation_time <= bounds[1, time_dim]
    ):
        raise ValueError("Invalid evaluation clock or bounds")
    if fidelity_dim is None:
        if fidelity_levels is not None:
            raise ValueError("Fidelity levels require a fidelity dimension")
        levels = [None]
    else:
        if (
            type(fidelity_dim) is not int
            or not 0 <= fidelity_dim < bounds.shape[-1]
            or fidelity_dim == time_dim
            or fidelity_levels is None
            or fidelity_levels.ndim != 1
            or not len(fidelity_levels)
            or not torch.isfinite(fidelity_levels).all()
            or (fidelity_levels < bounds[0, fidelity_dim]).any()
            or (fidelity_levels > bounds[1, fidelity_dim]).any()
        ):
            raise ValueError("Invalid evaluation fidelity levels")
        levels = fidelity_levels.tolist()
    if (
        output_costs.shape != (len(levels), acquisition.model.num_outputs)
        or output_costs.dtype != bounds.dtype
        or output_costs.device != bounds.device
        or not torch.isfinite(output_costs).all()
        or (output_costs <= 0).any()
    ):
        raise ValueError("Expected positive output costs for each fidelity")
    if (
        type(q) is not int
        or q < 1
        or evaluation_masks.ndim != 2
        or evaluation_masks.shape[1] != acquisition.model.num_outputs
        or not len(evaluation_masks)
        or evaluation_masks.dtype != torch.bool
        or evaluation_masks.device != bounds.device
        or not evaluation_masks.any(-1).all()
    ):
        raise ValueError("Invalid batch size or evaluation masks")
    best = None
    for i, level in enumerate(levels):
        costs = output_costs[i]
        minimum = (evaluation_masks.to(costs) @ costs).min().item() * q
        if not budget.can_afford(minimum):
            continue
        fixed = dict(fixed_features or {})
        if time_dim in fixed and fixed[time_dim] != evaluation_time:
            raise ValueError("Fixed time conflicts with evaluation time")
        fixed[time_dim] = evaluation_time
        if fidelity_dim is not None:
            if fidelity_dim in fixed and fixed[fidelity_dim] != level:
                continue
            fixed[fidelity_dim] = level
        candidate, mask, value = optimize_acqf_decoupled(
            acquisition,
            bounds,
            evaluation_masks,
            q=q,
            fixed_features=fixed,
            output_costs=costs,
            budget=budget,
            **optimizer_kwargs,
        )
        predicted = (mask.to(costs) * costs).sum()
        for dim, expected in fixed.items():
            torch.testing.assert_close(
                candidate[:, dim], candidate.new_full((q,), expected), rtol=0, atol=1e-6
            )
        if not budget.can_afford(predicted.item()):
            raise RuntimeError("Selected batch exceeds remaining budget")
        if best is None or value.item() > best[2].item():
            best = candidate, mask, value, predicted
    if best is None:
        raise ValueError("No affordable evaluation batch")
    return best
