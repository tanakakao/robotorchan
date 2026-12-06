"""Arrival-aware sequential simulation for dynamic multi-region BO."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.trust_region.dynamic_multi import DynamicMultiRegionState
from robotorchan.optim.trust_region.dynamic_multi_search import propose_dynamic_multi_region
from robotorchan.temporal.drift import CUSUMState, RetrainingPolicy, predictive_residuals


@dataclass(frozen=True)
class DynamicMultiRegionResult:
    """Ragged region-local batches and diagnostics at each decision clock."""

    candidates: tuple[Tensor, ...]
    outcomes: tuple[Tensor, ...]
    decision_times: Tensor
    target_times: Tensor
    available_times: Tensor
    region_indices: Tensor
    training_counts: Tensor
    region_lengths: Tensor
    region_centers: Tensor
    region_generations: Tensor
    reference_values: Tensor
    final_state: DynamicMultiRegionState
    drift_scores: Tensor
    retention_actions: tuple[str, ...]


def run_dynamic_multi_region(
    train_X: Tensor,
    train_Y: Tensor,
    bounds: Tensor,
    decision_times: Tensor,
    target_times: Tensor,
    evaluate: Callable[[Tensor], Tensor],
    *,
    state: DynamicMultiRegionState,
    available_times: Tensor | None = None,
    initial_available_times: Tensor | None = None,
    time_dim: int = 0,
    context_indices: tuple[int, ...] = (),
    contexts: Tensor | None = None,
    forecast_scenarios: Tensor | None = None,
    forecast_weights: Tensor | None = None,
    variable_space: MixedVariableSpace | None = None,
    constraints: CandidateConstraints | None = None,
    max_count: int | None = None,
    max_age: float | None = None,
    half_life: float | None = None,
    noise_variance: float = 0.01,
    time_lengthscale: float = 0.2,
    fit_steps: int = 5,
    drift_policy: RetrainingPolicy | None = None,
    drift_window_size: int = 20,
    drift_half_life: float = 0.2,
    drift_allowance: float = 0.5,
    restart_on_drift: bool = False,
    num_candidates: int = 64,
    maximize: bool = True,
    seed: int = 0,
) -> DynamicMultiRegionResult:
    """Refit a common GP using only resolved observations at each decision.

    Evaluations are simulated at proposal time, but outcomes enter neither
    training nor region updates before arrival. Batches can have different
    sizes across regions. The final state is as of the last decision, not
    the last arrival. Future results remain reserved. This API starts from
    a fresh reservation ledger; it is not a resumable execution service.
    Optional region-specific CUSUM uses proposal-time predictive moments.
    Policy actions change history retention, not the frequency of GP fits.
    Drift-triggered restarts are opt-in and preserve the shared GP archive.
    Forecast selection never uses realized context. After selection, the
    frozen model supplies the center reference at the realized context.
    """
    if (
        train_X.ndim != 2
        or not len(train_X)
        or not train_X.is_floating_point()
        or train_Y.shape != (len(train_X), 1)
        or bounds.shape != (2, train_X.shape[-1])
        or type(time_dim) is not int
        or not 0 <= time_dim < train_X.shape[-1]
        or decision_times.ndim != 1
        or not len(decision_times)
        or target_times.shape != decision_times.shape
    ):
        raise ValueError("Invalid data, bounds or schedule shapes")
    tensors = (train_X, train_Y, bounds, decision_times, target_times)
    if any(
        t.dtype != train_X.dtype or t.device != train_X.device or not torch.isfinite(t).all()
        for t in tensors
    ):
        raise ValueError("Data and schedules must be finite and aligned")
    if (
        (bounds[1] <= bounds[0]).any()
        or ((train_X < bounds[0]) | (train_X > bounds[1])).any()
        or (decision_times.diff() <= 0).any()
        or (target_times < decision_times).any()
        or (train_X[:, time_dim] > decision_times[0]).any()
        or (target_times < bounds[0, time_dim]).any()
        or (target_times > bounds[1, time_dim]).any()
    ):
        raise ValueError("Invalid bounds or chronological schedule")
    if state.pending or state.completed or state.clock is not None:
        raise ValueError("A fresh reservation ledger is required")
    arrivals = target_times if available_times is None else available_times
    initial_arrivals = (
        train_X[:, time_dim] if initial_available_times is None else initial_available_times
    )
    for a, t in ((arrivals, target_times), (initial_arrivals, train_X[:, time_dim])):
        if (
            a.shape != t.shape
            or a.dtype != t.dtype
            or a.device != t.device
            or not torch.isfinite(a).all()
            or (a < t).any()
        ):
            raise ValueError("Availability must align and follow evaluation")
    if not (initial_arrivals <= decision_times[0]).any():
        raise ValueError("At least one initial observation must be available")
    if (
        not math.isfinite(noise_variance)
        or noise_variance <= 0
        or type(fit_steps) is not int
        or fit_steps < 1
    ):
        raise ValueError("Invalid fitting budget or physical observation variance")
    if (
        type(drift_window_size) is not int
        or drift_window_size < 1
        or not math.isfinite(drift_half_life)
        or drift_half_life <= 0
        or not math.isfinite(drift_allowance)
        or drift_allowance < 0
        or (restart_on_drift and drift_policy is None)
    ):
        raise ValueError("Invalid drift policy configuration")
    if contexts is None:
        contexts = train_X.new_empty(len(decision_times), 0)
    if (
        contexts.shape != (len(decision_times), len(context_indices))
        or contexts.dtype != train_X.dtype
        or contexts.device != train_X.device
        or not torch.isfinite(contexts).all()
    ):
        raise ValueError("Expected aligned known contexts")
    if forecast_scenarios is not None:
        if (
            forecast_scenarios.ndim != 3
            or forecast_scenarios.shape[0] != len(decision_times)
            or not forecast_scenarios.shape[1]
            or forecast_scenarios.shape[2] != len(context_indices)
            or not context_indices
            or forecast_scenarios.dtype != train_X.dtype
            or forecast_scenarios.device != train_X.device
            or not torch.isfinite(forecast_scenarios).all()
        ):
            raise ValueError("Expected aligned forecast scenario schedule")
        if forecast_weights is not None and (
            forecast_weights.shape != forecast_scenarios.shape[:2]
            or forecast_weights.dtype != train_X.dtype
            or forecast_weights.device != train_X.device
            or not torch.isfinite(forecast_weights).all()
            or (forecast_weights < 0).any()
            or not (forecast_weights > 0).any(dim=1).all()
        ):
            raise ValueError("Expected aligned forecast weight schedule")
    elif forecast_weights is not None:
        raise ValueError("Forecast weights require scenarios")
    if (
        any(type(j) is not int or not 0 <= j < train_X.shape[-1] for j in context_indices)
        or len(set(context_indices)) != len(context_indices)
        or time_dim in context_indices
    ):
        raise ValueError("Invalid context coordinates")
    dims = list(context_indices)
    if ((contexts < bounds[0, dims]) | (contexts > bounds[1, dims])).any():
        raise ValueError("Realized context outside bounds")
    if variable_space is not None:
        for row in contexts:
            variable_space.validate_fixed_features(
                dict(zip(context_indices, row.tolist(), strict=True))
            )
    cats = list(variable_space.categorical_dims) if variable_space is not None else None
    X, Y, A = train_X.clone(), train_Y.clone(), initial_arrivals.clone()
    pending = []
    candidates, outcomes, indices, counts = [], [], [], []
    lengths, centers, generations, references = [], [], [], []
    previous_centers, previous_generations = None, None
    diagnostics = [CUSUMState() for _ in state.regions]
    since_reset = 0
    drift_scores, actions = [], []

    def resolve(proposal_id, values, residuals, arrival):
        nonlocal state, since_reset
        record = dict(state.pending)[proposal_id]
        index = record.region_index
        current = record.generation == state.regions[index].restart_count
        state = state.complete(proposal_id, values, arrival_time=arrival, maximize=maximize)
        if drift_policy is None:
            return
        since_reset += len(values)
        if not current:
            return
        for residual in residuals.flatten().tolist():
            diagnostics[index], _ = diagnostics[index].update(
                residual, allowance=drift_allowance, threshold=drift_policy.retrain_threshold
            )
        if (
            restart_on_drift
            and max(diagnostics[index].positive, diagnostics[index].negative)
            >= drift_policy.retrain_threshold
            and state.regions[index].restart_count == record.generation
        ):
            state = state.restart_region(index)

    with torch.random.fork_rng(devices=[X.device.index or 0] if X.is_cuda else []):
        torch.manual_seed(seed)
        for i, (decision, target) in enumerate(zip(decision_times, target_times, strict=True)):
            now, at = float(decision), float(target)
            ready = sorted((r for r in pending if r[0] <= now), key=lambda r: r[0])
            pending = [r for r in pending if r[0] > now]
            for arrival, proposal_id, values, residuals in ready:
                resolve(proposal_id, values, residuals, arrival)
            scores = [max(item.positive, item.negative) for item in diagnostics]
            action = (
                "fixed"
                if drift_policy is None
                else drift_policy.decide(max(scores), observations_since_fit=since_reset)
            )
            count, decay = max_count, half_life
            if action in ("forget", "window_refit"):
                count = drift_window_size if count is None else min(count, drift_window_size)
            if action == "forget":
                decay = drift_half_life if decay is None else min(decay, drift_half_life)
            drift_scores.append(X.new_tensor(scores))
            actions.append(action)
            model = make_dynamic_gp(
                X,
                Y,
                decision_time=now,
                time_dim=time_dim,
                available_times=A,
                train_Yvar=torch.full_like(Y, noise_variance),
                time_lengthscale=time_lengthscale,
                cat_dims=cats,
                max_count=count,
                max_age=max_age,
                half_life=decay,
            )
            model.fit(optimizer_kwargs={"options": {"maxiter": fit_steps}})
            model.eval()
            if action in ("window_refit", "full_refit"):
                diagnostics = [CUSUMState() for _ in state.regions]
                since_reset = 0
            proposal = propose_dynamic_multi_region(
                model,
                state,
                bounds,
                decision_time=now,
                target_time=at,
                time_dim=time_dim,
                context_indices=context_indices,
                context=contexts[i] if forecast_scenarios is None else forecast_scenarios[i, 0],
                forecast_scenarios=None if forecast_scenarios is None else forecast_scenarios[i],
                forecast_weights=None if forecast_weights is None else forecast_weights[i],
                variable_space=variable_space,
                constraints=constraints,
                previous_centers=previous_centers,
                previous_generations=previous_generations,
                excluded_X=X,
                num_candidates=num_candidates,
                seed=seed + i,
                maximize=maximize,
            )
            proposal_id = str(i)
            previous_centers = proposal.centers
            previous_generations = tuple(region.restart_count for region in state.regions)
            actual = proposal.candidates.clone()
            reference = proposal.reference_value
            if forecast_scenarios is not None:
                actual[:, dims] = contexts[i]
                center = proposal.centers[proposal.region_index : proposal.region_index + 1].clone()
                center[:, dims] = contexts[i]
                with torch.no_grad():
                    reference = float(model.posterior(center).mean.item())
            state = state.reserve(
                proposal_id,
                region_index=proposal.region_index,
                decision_time=now,
                evaluation_time=at,
                reference_value=reference,
            )
            with torch.no_grad():
                prediction = model.posterior(actual)
                mean = prediction.mean
                variance = prediction.variance + noise_variance
                observed = evaluate(actual.clone())
            if (
                observed.shape != (len(proposal.candidates), 1)
                or observed.dtype != X.dtype
                or observed.device != X.device
                or not torch.isfinite(observed).all()
            ):
                raise ValueError("Evaluation must return aligned finite scalar outcomes")
            arrival = float(arrivals[i])
            residuals, _ = predictive_residuals(observed, mean, variance)
            pending.append((arrival, proposal_id, observed.detach().clone(), residuals))
            counts.append(len(model.raw_train_X))
            candidates.append(actual)
            outcomes.append(observed)
            indices.append(proposal.region_index)
            lengths.append(X.new_tensor([region.length for region in state.regions]))
            centers.append(proposal.centers)
            generations.append(previous_generations)
            references.append(reference)
            X = torch.cat((X, actual))
            Y = torch.cat((Y, observed))
            A = torch.cat((A, arrivals[i].expand(len(observed))))
            # Immediate arrivals belong to the current decision clock.
            if arrival == now:
                resolve(proposal_id, observed, residuals, arrival)
                pending.pop()
    return DynamicMultiRegionResult(
        candidates=tuple(candidates),
        outcomes=tuple(outcomes),
        decision_times=decision_times.clone(),
        target_times=target_times.clone(),
        available_times=arrivals.clone(),
        region_indices=torch.tensor(indices, dtype=torch.long, device=X.device),
        training_counts=torch.tensor(counts, dtype=torch.long, device=X.device),
        region_lengths=torch.stack(lengths),
        region_centers=torch.stack(centers),
        region_generations=torch.tensor(generations, dtype=torch.long, device=X.device),
        reference_values=X.new_tensor(references),
        final_state=state,
        drift_scores=torch.stack(drift_scores),
        retention_actions=tuple(actions),
    )
