"""Time-aware acquisition optimization without optimizing exogenous time."""

from collections.abc import Sequence
from typing import Any

import torch
from botorch.acquisition.acquisition import AcquisitionFunction, OneShotAcquisitionFunction
from torch import Tensor

from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.contextual import ContextualOptimizer
from robotorchan.optim.dispatch import OptimizerName
from robotorchan.optim.domains.variable_space import MixedVariableSpace


def optimize_acqf_at_time(
    acq_function: AcquisitionFunction,
    bounds: Tensor,
    *,
    target_time: float,
    decision_time: float,
    time_dim: int = 0,
    context_indices: Sequence[int] = (),
    context: Tensor | None = None,
    q: int = 1,
    optimizer: OptimizerName = "botorch",
    variable_space: MixedVariableSpace | None = None,
    constraints: CandidateConstraints | None = None,
    **optimizer_kwargs: Any,
) -> tuple[Tensor, Tensor]:
    """Optimize full-input candidates at one known future evaluation time.

    Time is exogenous and fixed across q. The caller supplies a model
    trained only on data available at decision_time. Other known context
    may be fixed, while all remaining dimensions are decisions.
    """
    if isinstance(acq_function, OneShotAcquisitionFunction):
        raise NotImplementedError("Temporal one-shot acquisitions require dedicated optimization")
    if bounds.ndim != 2 or bounds.shape[0] != 2:
        raise ValueError("bounds must have shape (2, d)")
    d = bounds.shape[-1]
    if type(time_dim) is not int or not -d <= time_dim < d:
        raise ValueError("Invalid time dimension")
    time_dim %= d
    indices = (time_dim, *context_indices)
    if any(type(i) is not int or not 0 <= i < d for i in indices):
        raise ValueError("Context dimensions must be valid original coordinates")
    if len(set(indices)) != len(indices):
        raise ValueError("Time and other context dimensions must be distinct")
    times = bounds.new_tensor([decision_time, target_time])
    if not torch.isfinite(times).all() or times[1] < times[0]:
        raise ValueError("Target time must be finite and no earlier than decision time")
    if context is None:
        if context_indices:
            raise ValueError("Other context requires explicit values")
        context = bounds.new_empty(0)
    if (
        context.shape != (len(context_indices),)
        or context.dtype != bounds.dtype
        or context.device != bounds.device
    ):
        raise ValueError("Context must align with bounds and context indices")
    if variable_space is not None and time_dim not in variable_space.continuous_dims:
        raise ValueError("Time must be continuous")
    decisions = tuple(i for i in range(d) if i not in indices)
    search = ContextualOptimizer(
        decision_indices=decisions,
        context_indices=indices,
        bounds=bounds,
        optimizer=optimizer,
        variable_space=variable_space,
        constraints=constraints,
    )
    return search.optimize(
        acq_function=acq_function,
        context=torch.cat((times[1:], context)),
        q=q,
        **optimizer_kwargs,
    )
