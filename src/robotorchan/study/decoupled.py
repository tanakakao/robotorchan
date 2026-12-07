"""Connect partial Study observations to existing decoupled acquisitions."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from robotorchan.acquisition.factory import create_acquisition
from robotorchan.optim.decoupled import optimize_acqf_decoupled
from robotorchan.optim.temporal_decoupled import optimize_temporal_decoupled
from robotorchan.study.trial import TrialState
from robotorchan.workflow.components import SelectionStatus
from robotorchan.workflow.cost_budget import CostBudget
from robotorchan.workflow.problem import ProblemSpec
from robotorchan.workflow.recommendation import WorkflowRecommendation, check_compatibility


def create_decoupled_proposer(
    *,
    parameter_names: Sequence[str],
    output_names: Sequence[str],
    evaluation_masks: Tensor,
    model_factory: Callable[..., Any],
    acquisition_factory: str | Callable[..., Any] | None = None,
    recommendation: WorkflowRecommendation | None = None,
    problem_spec: ProblemSpec | None = None,
    acquisition_kwargs: Mapping[str, Any] | None = None,
    optimizer_kwargs: Mapping[str, Any] | None = None,
    allow_pending: bool = False,
    pending_fantasies: bool = False,
    output_costs: Mapping[str, float] | None = None,
    total_budget: float | None = None,
    temporal: bool = False,
    fidelity_name: str | None = None,
    fidelity_costs: Mapping[float, Mapping[str, float]] | None = None,
) -> Callable[..., Any]:
    """Build a proposer using output-specific training data and existing optimization.

    Factories receive named training pairs and a fitted model, respectively.
    The model factory owns fitting and initial data for outputs without observations.
    Pending evaluations are rejected by default. With pending_fantasies, native
    hypervolume KG incorporates outstanding output evaluations. Otherwise opt-in
    ignores pending information.
    """
    if recommendation is not None:
        if acquisition_factory is not None:
            raise ValueError("recommendation cannot accompany acquisition_factory.")
        if problem_spec is None or not problem_spec.decoupled:
            raise ValueError("recommendation requires a decoupled problem_spec.")
        if problem_spec.masked_pending != pending_fantasies:
            raise ValueError("problem_spec masked_pending must match pending_fantasies.")
        if recommendation.compatibility.status not in (
            SelectionStatus.COMPATIBLE,
            SelectionStatus.CONDITIONAL,
        ):
            raise ValueError("recommendation must be compatible or conditional.")
        decision = check_compatibility(
            problem_spec,
            model=recommendation.model_name,
            acquisition=recommendation.acquisition_name,
            optimizer=recommendation.optimizer_name,
            search_strategy=recommendation.search_strategy_name,
        )
        if decision.status not in (SelectionStatus.COMPATIBLE, SelectionStatus.CONDITIONAL):
            raise ValueError(f"Incompatible decoupled recommendation: {decision.reasons}")
        if problem_spec.temporal != temporal:
            raise ValueError("Temporal setting must match problem_spec.")
        if temporal and recommendation.optimizer_name != "optimize_temporal_decoupled":
            raise ValueError("Study currently supports shared fixed-cost temporal evaluation.")
        acquisition_factory = recommendation.acquisition_name
    elif problem_spec is not None:
        raise ValueError("problem_spec requires a recommendation.")
    if acquisition_factory is None:
        raise ValueError("Specify acquisition_factory or recommendation.")
    parameters = tuple(parameter_names)
    outputs = tuple(output_names)
    options = dict(optimizer_kwargs or {})
    if not parameters or len(set(parameters)) != len(parameters):
        raise ValueError("parameter_names must be nonempty and unique.")
    if not outputs or len(set(outputs)) != len(outputs):
        raise ValueError("output_names must be nonempty and unique.")
    if (
        evaluation_masks.ndim != 2
        or evaluation_masks.shape[1] != len(outputs)
        or evaluation_masks.dtype != torch.bool
        or not len(evaluation_masks)
        or not evaluation_masks.any(dim=-1).all()
    ):
        raise ValueError("evaluation_masks must contain nonempty boolean output selections.")
    masks = evaluation_masks.detach().clone()
    if (fidelity_name is None) != (fidelity_costs is None):
        raise ValueError("Specify fidelity_name and fidelity_costs together.")
    if fidelity_costs is not None and (
        not temporal or fidelity_name not in parameters or output_costs is not None
    ):
        raise ValueError("Fidelity costs require a temporal proposer and named fidelity.")
    if (output_costs is None and fidelity_costs is None) != (total_budget is None):
        raise ValueError("Specify costs and total_budget together.")
    if temporal and total_budget is None:
        raise ValueError("Temporal decoupled proposer requires output costs and budget.")
    if temporal and {"fidelity_dim", "fidelity_levels"} & options.keys():
        raise ValueError("Configure fidelity through fidelity_name and fidelity_costs.")
    costs = dict(output_costs or {})
    levels = {level: dict(row) for level, row in (fidelity_costs or {}).items()}
    if fidelity_costs is not None and (
        not levels or any(not torch.isfinite(torch.tensor(level)) for level in levels)
    ):
        raise ValueError("Fidelity levels must be nonempty and finite.")
    if total_budget is not None:
        for row in levels.values() if levels else (costs,):
            if set(row) != set(outputs):
                raise ValueError("Costs must cover exactly the configured outputs.")
            if any(not torch.isfinite(torch.tensor(v)) or v <= 0 for v in row.values()):
                raise ValueError("Output costs must be positive and finite.")
        CostBudget(total_budget)
        if {"output_costs", "mask_costs", "cost_function", "budget"} & options.keys():
            raise ValueError("Budget configuration conflicts with optimizer_kwargs.")

    def cost_for(params, name):
        if levels:
            level = params[fidelity_name]
            if level not in levels:
                raise ValueError("Trial fidelity has no configured cost.")
            return levels[level][name]
        return costs[name]

    def budget_from_history(history):
        ledger = CostBudget(total_budget)
        for trial in history:
            for name in set(trial.observations) | set(trial.actual_costs):
                ledger.record(
                    trial.actual_costs[name]
                    if name in trial.actual_costs
                    else cost_for(trial.params, name)
                )
        for trial in history:
            if trial.state is TrialState.RUNNING:
                for name in trial.evaluation_mask:
                    if name not in trial.observations:
                        ledger.reserve(f"{trial.number}:{name}", cost_for(trial.params, name))
        return ledger

    def check_retry_budget(history, remaining, *, params=None):
        if total_budget is not None and not budget_from_history(history).can_afford(
            sum(cost_for(params, name) for name in remaining)
        ):
            raise ValueError("Insufficient evaluation budget for retry.")

    def propose(
        history,
        bounds,
        *,
        q,
        fixed_features,
        decision_time=None,
        evaluation_time=None,
        time_dim=None,
    ):
        if problem_spec is not None and q != problem_spec.q:
            raise ValueError("Requested q must match problem_spec.q.")
        if temporal != (decision_time is not None):
            raise ValueError("Temporal proposer and ask clocks must agree.")

        def arrived(trial, name):
            return name in trial.observations and (
                not temporal or trial.output_available_times[name] <= decision_time
            )

        def unresolved(trial, name):
            if name not in trial.evaluation_mask or arrived(trial, name):
                return False
            return trial.state is TrialState.RUNNING or (temporal and name in trial.observations)

        pending = [t for t in history if any(unresolved(t, name) for name in outputs)]
        if not (allow_pending or pending_fantasies) and pending:
            raise ValueError("Pending evaluations require an explicit pending policy.")
        data = {}
        for name in outputs:
            observed = [trial for trial in history if arrived(trial, name)]
            X = bounds.new_tensor(
                [[trial.params[key] for key in parameters] for trial in observed]
            ).reshape(-1, len(parameters))
            Y = bounds.new_tensor([trial.observations[name] for trial in observed]).reshape(-1, 1)
            data[name] = (X, Y)
        call_options = dict(options)
        if total_budget is not None:
            ledger = budget_from_history(history)
            if ledger.exhausted:
                raise ValueError("Evaluation budget exhausted.")
            if levels:
                call_options["output_costs"] = bounds.new_tensor(
                    [[row[n] for n in outputs] for row in levels.values()]
                )
                call_options["fidelity_dim"] = parameters.index(fidelity_name)
                call_options["fidelity_levels"] = bounds.new_tensor(list(levels))
            else:
                call_options["output_costs"] = bounds.new_tensor([costs[n] for n in outputs])
            call_options["budget"] = ledger
        model = model_factory(data)
        kwargs = dict(acquisition_kwargs or {})
        if isinstance(acquisition_factory, str):
            acq = create_acquisition(acquisition_factory, model=model, **kwargs)
        else:
            acq = acquisition_factory(model, **kwargs)
        if pending_fantasies and pending:
            pending_X = bounds.new_tensor(
                [[trial.params[key] for key in parameters] for trial in pending]
            )
            pending_mask = torch.tensor(
                [[unresolved(t, name) for name in outputs] for t in pending],
                dtype=torch.bool,
                device=bounds.device,
            )
            acq.set_X_pending(pending_X, X_pending_evaluation_mask=pending_mask)
        if temporal:
            if not levels:
                call_options["output_costs"] = call_options["output_costs"].unsqueeze(0)
            points, mask, value, _ = optimize_temporal_decoupled(
                acq,
                bounds,
                masks.to(device=bounds.device),
                q=q,
                decision_time=decision_time,
                evaluation_time=evaluation_time,
                time_dim=time_dim,
                fixed_features=fixed_features,
                **call_options,
            )
            return points, mask, value
        return optimize_acqf_decoupled(
            acq,
            bounds,
            masks.to(device=bounds.device),
            q=q,
            fixed_features=fixed_features,
            **call_options,
        )

    propose.supports_temporal = temporal
    propose.fidelity_name = fidelity_name
    propose.check_retry_budget = check_retry_budget
    return propose
