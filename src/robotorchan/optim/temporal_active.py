"""Sequential temporal active learning with explicit observation arrival clocks."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from torch import Tensor

from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.dispatch import OptimizerName
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic import optimize_acqf_at_time


@dataclass
class TemporalALResult:
    candidates: Tensor
    outcomes: Tensor
    decision_times: Tensor
    target_times: Tensor
    available_times: Tensor
    training_counts: Tensor
    acquisition_values: Tensor
    retained_indices: tuple[Tensor, ...]


def run_temporal_al(
    train_X: Tensor,
    train_Y: Tensor,
    bounds: Tensor,
    *,
    decision_times: Tensor,
    target_times: Tensor,
    available_times: Tensor,
    initial_available_times: Tensor,
    fit_model: Callable[[Tensor, Tensor, float], Model],
    make_acquisition: Callable[[Model, float, float, Tensor], AcquisitionFunction],
    evaluate: Callable[[Tensor], Tensor],
    time_dim: int = 0,
    q: int = 1,
    window_size: int | None = None,
    context_indices: tuple[int, ...] = (),
    contexts: Tensor | None = None,
    variable_space: MixedVariableSpace | None = None,
    constraints: CandidateConstraints | None = None,
    num_candidates: int = 64,
    seed: int = 0,
    optimizer: OptimizerName = "sobol",
    optimizer_kwargs: dict[str, Any] | None = None,
    select_training: Callable[[Tensor, Tensor, Tensor, float], Tensor] | None = None,
) -> TemporalALResult:
    """Simulate sequential learning with delayed labels and pluggable fitted models.

    The acquisition callback receives model, decision time, target time and
    pending input rows (never their labels). The fit callback receives only
    arrived observations, optionally restricted to the latest arrival window.
    An optional retention callback receives arrived rows, labels, arrival times
    and clock, and returns a boolean mask before the arrival window is applied.
    Evaluation is simulated at proposal time; labels remain hidden until arrival.
    """
    if (
        train_X.ndim != 2
        or not len(train_X)
        or train_Y.ndim != 2
        or len(train_Y) != len(train_X)
        or bounds.shape != (2, train_X.shape[-1])
        or not train_X.is_floating_point()
        or train_X.dtype != bounds.dtype
        or train_X.device != bounds.device
        or train_Y.device != train_X.device
        or not torch.isfinite(train_X).all()
        or not torch.isfinite(train_Y).all()
        or not torch.isfinite(bounds).all()
        or (bounds[0] > bounds[1]).any()
    ):
        raise ValueError("Invalid training data or bounds")
    d = train_X.shape[-1]
    if type(time_dim) is not int or not -d <= time_dim < d:
        raise ValueError("Invalid time dimension")
    time_dim %= d
    if type(q) is not int or q < 1 or num_candidates < 1:
        raise ValueError("Expected positive q and candidate count")
    if window_size is not None and (type(window_size) is not int or window_size < 1):
        raise ValueError("Window size must be a positive integer")
    if decision_times.ndim != 1 or not len(decision_times):
        raise ValueError("Expected nonempty decision schedule")
    for times, shape in (
        (decision_times, decision_times.shape),
        (target_times, decision_times.shape),
        (available_times, decision_times.shape),
        (initial_available_times, (len(train_X),)),
    ):
        if (
            times.shape != shape
            or times.dtype != train_X.dtype
            or times.device != train_X.device
            or not torch.isfinite(times).all()
        ):
            raise ValueError("Invalid aligned time schedule")
    if (
        (decision_times[1:] < decision_times[:-1]).any()
        or (target_times < decision_times).any()
        or (available_times < target_times).any()
        or (initial_available_times < train_X[:, time_dim]).any()
        or not (initial_available_times <= decision_times[0]).any()
    ):
        raise ValueError("Invalid chronological observation schedule")
    if contexts is None:
        if context_indices:
            raise ValueError("Context values are required")
        contexts = train_X.new_empty((len(decision_times), 0))
    if (
        contexts.shape != (len(decision_times), len(context_indices))
        or contexts.dtype != train_X.dtype
        or contexts.device != train_X.device
        or not torch.isfinite(contexts).all()
    ):
        raise ValueError("Invalid context schedule")
    if variable_space is not None and not torch.equal(variable_space.bounds, bounds):
        raise ValueError("Variable space bounds must match bounds")

    X, Y, arrivals = train_X.clone(), train_Y.clone(), initial_available_times.clone()
    candidates, outcomes, counts, values, retained = [], [], [], [], []
    for i, clock in enumerate(decision_times):
        ready = torch.where(arrivals <= clock)[0]
        ready = ready[torch.argsort(arrivals[ready], stable=True)]
        if select_training is not None:
            mask = select_training(X[ready], Y[ready], arrivals[ready], float(clock))
            if (
                mask.shape != ready.shape
                or mask.dtype != torch.bool
                or mask.device != ready.device
                or not mask.any()
            ):
                raise ValueError("Retention callback must select nonempty arrived rows")
            ready = ready[mask]
        if window_size is not None:
            ready = ready[-window_size:]
        retained.append(ready.clone())
        pending = X[arrivals > clock].detach().clone()
        model = fit_model(X[ready], Y[ready], float(clock))
        model.eval()
        acquisition = make_acquisition(model, float(clock), float(target_times[i]), pending)
        options = {"raw_samples": num_candidates, **(optimizer_kwargs or {})}
        if optimizer in {"random", "sobol", "de", "cmaes", "ga", "pso", "hybrid"}:
            options.setdefault("seed", seed + i)
        candidate, value = optimize_acqf_at_time(
            acquisition,
            bounds,
            decision_time=float(clock),
            target_time=float(target_times[i]),
            time_dim=time_dim,
            context_indices=context_indices,
            context=contexts[i],
            q=q,
            optimizer=optimizer,
            variable_space=variable_space,
            constraints=constraints,
            **options,
        )
        candidate = candidate.detach()
        observed = evaluate(candidate.clone())
        if (
            observed.shape != (q, train_Y.shape[-1])
            or observed.dtype != train_Y.dtype
            or observed.device != train_Y.device
            or not torch.isfinite(observed).all()
        ):
            raise ValueError("Evaluation must preserve training outcome shape and dtype")
        observed = observed.detach().clone()
        X = torch.cat((X, candidate))
        Y = torch.cat((Y, observed))
        arrivals = torch.cat((arrivals, available_times[i].expand(q)))
        candidates.append(candidate)
        outcomes.append(observed)
        counts.append(len(ready))
        values.append(value.detach().reshape(()))
    return TemporalALResult(
        candidates=torch.stack(candidates),
        outcomes=torch.stack(outcomes),
        decision_times=decision_times.clone(),
        target_times=target_times.clone(),
        available_times=available_times.clone(),
        training_counts=torch.tensor(counts, device=train_X.device),
        acquisition_values=torch.stack(values),
        retained_indices=tuple(retained),
    )
