"""Sequential temporal active learning with explicit observation arrival clocks."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from torch import Tensor

from robotorchan.acquisition.forecast import ForecastAwareAcquisition
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.dispatch import OptimizerName
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.forecast_constraints import forecast_candidate_constraints
from robotorchan.optim.temporal_combinatorial import (
    optimize_temporal_discrete,
    optimize_temporal_hamming,
)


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
    forecast_scenarios: Tensor | None = None,
    forecast_weights: Tensor | None = None,
    forecast_log_utility: bool = False,
    discrete_designs: Tensor | None = None,
    exclude_previous_times: bool = False,
    max_discrete_batches: int = 100_000,
    hamming_restarts: Tensor | None = None,
    hamming_max_steps: int = 100,
) -> TemporalALResult:
    """Simulate sequential learning with delayed labels and pluggable fitted models.

    The acquisition callback receives model, decision time, target time and
    pending input rows (never their labels). The fit callback receives only
    arrived observations, optionally restricted to the latest arrival window.
    An optional retention callback receives arrived rows, labels, arrival times
    and clock, and returns a boolean mask before the arrival window is applied.
    Evaluation is simulated at proposal time; labels remain hidden until arrival.
    With forecasts, the callback receives only pending rows whose evaluation
    time has passed (their context is assumed observed then). Future pending
    contexts are unknown and excluded, not replaced with oracle values.
    Scenario utilities are averaged before realized context is inserted.
    A decision-only discrete_designs pool enables exact finite batch search.
    All scheduled rows exclude duplicate decisions at the same target time,
    including reservations whose realized context is not yet known.
    Alternatively, hamming_restarts enables q=1 local search using a shared
    decision-only restart pool. The two discrete modes are mutually exclusive.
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
    if hamming_restarts is not None and (
        discrete_designs is not None or q != 1 or variable_space is None
    ):
        raise ValueError("Hamming mode requires q=1, a variable space and no finite pool")
    if exclude_previous_times and discrete_designs is None and hamming_restarts is None:
        raise ValueError("Historical exclusions require a discrete search mode")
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
    if (
        any(type(i) is not int or not 0 <= i < d for i in context_indices)
        or len(set(context_indices)) != len(context_indices)
        or time_dim in context_indices
    ):
        raise ValueError("Time and context coordinates must be distinct and valid")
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
    if ((target_times < bounds[0, time_dim]) | (target_times > bounds[1, time_dim])).any():
        raise ValueError("Target time outside bounds")
    dims = list(context_indices)
    if ((contexts < bounds[0, dims]) | (contexts > bounds[1, dims])).any():
        raise ValueError("Context outside bounds")
    if variable_space is not None:
        if not torch.equal(variable_space.bounds, bounds):
            raise ValueError("Variable space bounds must match bounds")
        if time_dim not in variable_space.continuous_dims:
            raise ValueError("Time must be continuous")
        for row in contexts:
            variable_space.validate_fixed_features(
                dict(zip(context_indices, row.tolist(), strict=True))
            )

    if forecast_scenarios is not None:
        if (
            not context_indices
            or forecast_scenarios.ndim != 3
            or forecast_scenarios.shape[0] != len(decision_times)
            or forecast_scenarios.shape[1] < 1
            or forecast_scenarios.shape[2] != len(context_indices)
            or forecast_scenarios.dtype != train_X.dtype
            or forecast_scenarios.device != train_X.device
            or not torch.isfinite(forecast_scenarios).all()
        ):
            raise ValueError("Invalid forecast context schedule")
        for scenario in forecast_scenarios.flatten(0, 1):
            fixed = dict(zip(context_indices, scenario.tolist(), strict=True))
            for dim, value in fixed.items():
                if not float(bounds[0, dim]) <= value <= float(bounds[1, dim]):
                    raise ValueError("Forecast context outside bounds")
            if variable_space is not None:
                variable_space.validate_fixed_features(fixed)
        if forecast_weights is not None and (
            forecast_weights.shape != forecast_scenarios.shape[:2]
            or forecast_weights.dtype != train_X.dtype
            or forecast_weights.device != train_X.device
            or not torch.isfinite(forecast_weights).all()
            or (forecast_weights < 0).any()
            or not (forecast_weights > 0).any(dim=1).all()
        ):
            raise ValueError("Invalid forecast scenario weights")
    elif forecast_weights is not None or forecast_log_utility:
        raise ValueError("Forecast weights and log utility require scenarios")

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
        pending_mask = arrivals > clock
        if forecast_scenarios is not None:
            pending_mask = pending_mask & (X[:, time_dim] <= clock)
        pending = X[pending_mask].detach().clone()
        model = fit_model(X[ready], Y[ready], float(clock))
        model.eval()
        acquisition = make_acquisition(model, float(clock), float(target_times[i]), pending)
        search_context = contexts[i]
        round_constraints = constraints
        if forecast_scenarios is not None:
            scenarios = forecast_scenarios[i]
            search_context = scenarios[0]
            acquisition = ForecastAwareAcquisition(
                acquisition,
                context_indices,
                scenarios,
                weights=None if forecast_weights is None else forecast_weights[i],
                log_utility=forecast_log_utility,
            )
            if constraints is not None:
                round_constraints = forecast_candidate_constraints(
                    constraints, context_indices, scenarios, include_nominal=False
                )
        if hamming_restarts is not None:
            result = optimize_temporal_hamming(
                acquisition,
                hamming_restarts,
                variable_space,
                decision_time=float(clock),
                target_time=float(target_times[i]),
                time_dim=time_dim,
                context_indices=context_indices,
                context=search_context,
                evaluated_X=X[arrivals <= clock],
                pending_X=X[arrivals > clock],
                exclude_previous_times=exclude_previous_times,
                constraints=round_constraints,
                max_steps=hamming_max_steps,
            )
            candidate, value = result.candidates, result.acquisition_value
        elif discrete_designs is not None:
            candidate, value = optimize_temporal_discrete(
                acquisition,
                discrete_designs,
                bounds,
                decision_time=float(clock),
                target_time=float(target_times[i]),
                time_dim=time_dim,
                context_indices=context_indices,
                context=search_context,
                variable_space=variable_space,
                evaluated_X=X[arrivals <= clock],
                pending_X=X[arrivals > clock],
                exclude_previous_times=exclude_previous_times,
                constraints=round_constraints,
                q=q,
                max_batches=max_discrete_batches,
            )
        else:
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
                context=search_context,
                q=q,
                optimizer=optimizer,
                variable_space=variable_space,
                constraints=round_constraints,
                **options,
            )
        candidate = candidate.detach()
        if forecast_scenarios is not None:
            candidate = candidate.clone()
            candidate[:, list(context_indices)] = contexts[i]
            if ((candidate < bounds[0]) | (candidate > bounds[1])).any():
                raise ValueError("Realized context outside bounds")
            if variable_space is not None:
                variable_space.validate_fixed_features(
                    dict(zip(context_indices, contexts[i].tolist(), strict=True))
                )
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
