"""Sequential dynamic BO with explicit evaluation and label-availability clocks."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from botorch.sampling.normal import SobolQMCNormalSampler
from torch import Tensor

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.dynamic_lookahead import DynamicKnowledgeGradient
from robotorchan.acquisition.forecast import ForecastAwareAcquisition, make_forecast_logei
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.backends.sampling import (
    sample_candidate_batches,
    sample_mixed_candidate_batches,
)
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.constraints.evaluation import candidate_is_feasible
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.dynamic_sampling import select_dynamic_thompson_candidates
from robotorchan.optim.forecast_constraints import forecast_candidate_constraints
from robotorchan.optim.trust_region.dynamic import (
    dynamic_trust_region_bounds,
    update_dynamic_trust_region,
)
from robotorchan.optim.trust_region.turbo import TuRBOState
from robotorchan.temporal.drift import CUSUMState, RetrainingPolicy


@dataclass(frozen=True)
class DynamicBOResult:
    """Proposed and evaluated batches; diagnostics reflect information at decision time."""

    candidates: Tensor
    outcomes: Tensor
    decision_times: Tensor
    target_times: Tensor
    available_times: Tensor
    training_counts: Tensor
    drift_scores: Tensor
    actions: tuple[str, ...]
    trust_region_lengths: Tensor | None = None
    trust_region_centers: Tensor | None = None
    trust_region_restarts: Tensor | None = None


def run_dynamic_bo(
    train_X: Tensor,
    train_Y: Tensor,
    bounds: Tensor,
    decision_times: Tensor,
    target_times: Tensor,
    evaluate: Callable[[Tensor], Tensor],
    *,
    available_times: Tensor | None = None,
    initial_available_times: Tensor | None = None,
    time_dim: int = 0,
    q: int = 1,
    method: Literal["ucb", "ei", "ts", "kg"] = "ucb",
    retention: Literal["full", "window", "discount", "restart", "adaptive"] = "full",
    window_size: int = 20,
    half_life: float = 0.2,
    restart_interval: int = 5,
    noise_variance: float = 0.01,
    time_lengthscale: float = 0.2,
    beta: float = 2.0,
    maximize: bool = True,
    policy: RetrainingPolicy | None = None,
    allowance: float = 0.5,
    context_indices: Sequence[int] = (),
    contexts: Tensor | None = None,
    variable_space: MixedVariableSpace | None = None,
    constraints: CandidateConstraints | None = None,
    trust_region: TuRBOState | None = None,
    forecast_scenarios: Tensor | None = None,
    forecast_weights: Tensor | None = None,
    lookahead_times: Tensor | None = None,
    lookahead_contexts: Tensor | None = None,
    num_fantasies: int = 32,
    num_candidates: int = 64,
    fit_steps: int = 5,
    seed: int = 0,
) -> DynamicBOResult:
    """Run a simulation with known schedules and a black-box evaluation callback.

    Outcomes are generated at proposal time for simulation convenience but
    cannot enter training or drift diagnostics before their availability.
    Each round reconstructs and fits a GP; adaptive actions change retention,
    not the number of hyperparameter fits. CUSUM uses the physical observation
    noise and the predictive moments saved when a candidate was proposed.
    Restart periodically retains evaluations at or after a new boundary.
    If that interval has no resolved data, use the latest resolved batch
    of up to q observations as a cold-start fallback. No real-time scheduler
    or asynchronous execution is implied. Optional trust-region adaptation uses
    a target-time posterior-mean center and updates only on resolved batches.
    Time, context and discrete coordinates retain their global bounds.
    With forecasts, proposal search uses the first forecast scenario as a
    fixed placeholder, never the realized context. Realized contexts are used
    only for simulated evaluation and subsequent arrival-aware diagnostics.
    KG uses a finite future reference
    set and requires observation arrival no later than its lookahead time.
    """
    if (
        train_X.ndim != 2
        or not len(train_X)
        or train_Y.shape != (len(train_X), 1)
        or bounds.shape != (2, train_X.shape[-1])
        or not train_X.is_floating_point()
        or not 0 <= time_dim < train_X.shape[-1]
        or decision_times.ndim != 1
        or not len(decision_times)
        or target_times.shape != decision_times.shape
    ):
        raise ValueError("Invalid initial data, bounds or schedule shapes")
    tensors = (train_Y, bounds, decision_times, target_times)
    if any(t.dtype != train_X.dtype or t.device != train_X.device for t in tensors):
        raise ValueError("Data, bounds and schedule must share dtype and device")
    if not all(torch.isfinite(t).all() for t in (train_X, *tensors)):
        raise ValueError("Data, bounds and schedule must be finite")
    if (bounds[0] >= bounds[1]).any() or (decision_times.diff() <= 0).any():
        raise ValueError("Bounds must increase and decisions must be strictly chronological")
    if (target_times < decision_times).any():
        raise ValueError("Target times cannot precede decisions")
    if ((train_X < bounds[0]) | (train_X > bounds[1])).any():
        raise ValueError("Initial inputs must lie within bounds")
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
            raise ValueError("Availability must align and not precede evaluation")
    if (train_X[:, time_dim] > decision_times[0]).any():
        raise ValueError("Initial archive cannot contain future evaluation times")
    if not (initial_arrivals <= decision_times[0]).any():
        raise ValueError("At least one initial observation must be available")
    if method not in ("ucb", "ei", "ts", "kg") or retention not in (
        "full",
        "window",
        "discount",
        "restart",
        "adaptive",
    ):
        raise ValueError("Unknown acquisition or retention")
    if min(q, window_size, restart_interval, fit_steps) < 1 or num_candidates < q:
        raise ValueError("Invalid batch, retention or fitting budget")
    if not math.isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("Physical observation variance must be positive and finite")
    if not math.isfinite(allowance) or allowance < 0:
        raise ValueError("Allowance must be finite and nonnegative")
    if time_dim in context_indices or len(set(context_indices)) != len(context_indices):
        raise ValueError("Time and context must be distinct")
    if any(i < 0 or i >= train_X.shape[-1] for i in context_indices):
        raise ValueError("Invalid context coordinates")
    if contexts is None:
        contexts = train_X.new_empty(len(decision_times), 0)
    if (
        contexts.shape != (len(decision_times), len(context_indices))
        or contexts.dtype != train_X.dtype
        or contexts.device != train_X.device
        or not torch.isfinite(contexts).all()
    ):
        raise ValueError("Context schedule must align")
    if variable_space is not None and not torch.equal(variable_space.bounds, bounds):
        raise ValueError("Variable space bounds must match")
    if forecast_scenarios is not None:
        if method not in ("ucb", "ei") or not context_indices:
            raise ValueError("Forecast requires UCB/EI and context")
        if (
            forecast_scenarios.ndim != 3
            or forecast_scenarios.shape[0] != len(decision_times)
            or forecast_scenarios.shape[2] != len(context_indices)
            or not forecast_scenarios.shape[1]
            or forecast_scenarios.dtype != train_X.dtype
            or forecast_scenarios.device != train_X.device
            or not torch.isfinite(forecast_scenarios).all()
        ):
            raise ValueError("Forecast scenarios must align with rounds and context")
        for scenario in forecast_scenarios.flatten(0, 1):
            for dim, value in zip(context_indices, scenario.tolist(), strict=True):
                if not float(bounds[0, dim]) <= value <= float(bounds[1, dim]):
                    raise ValueError("Forecast context outside bounds")
            if variable_space is not None:
                variable_space.validate_fixed_features(
                    dict(zip(context_indices, scenario.tolist(), strict=True))
                )
        if forecast_weights is not None and (
            forecast_weights.shape != forecast_scenarios.shape[:2]
            or forecast_weights.dtype != train_X.dtype
            or forecast_weights.device != train_X.device
            or not torch.isfinite(forecast_weights).all()
            or (forecast_weights < 0).any()
            or not (forecast_weights > 0).any(dim=1).all()
        ):
            raise ValueError("Forecast weights must align and have positive mass per round")
    elif forecast_weights is not None:
        raise ValueError("Forecast weights require scenarios")
    if method == "kg":
        if (
            lookahead_times is None
            or lookahead_times.shape != decision_times.shape
            or lookahead_times.dtype != train_X.dtype
            or lookahead_times.device != train_X.device
            or not torch.isfinite(lookahead_times).all()
            or (lookahead_times < arrivals).any()
            or (lookahead_times <= target_times).any()
            or (lookahead_times > bounds[1, time_dim]).any()
        ):
            raise ValueError("Lookahead times must follow evaluation and allow observation arrival")
        if lookahead_contexts is None:
            if context_indices:
                raise ValueError("KG requires explicit future contexts")
            lookahead_contexts = train_X.new_empty(len(decision_times), 0)
        if (
            lookahead_contexts.shape != contexts.shape
            or lookahead_contexts.dtype != train_X.dtype
            or lookahead_contexts.device != train_X.device
            or not torch.isfinite(lookahead_contexts).all()
        ):
            raise ValueError("Lookahead contexts must align")
    elif lookahead_times is not None or lookahead_contexts is not None:
        raise ValueError("Lookahead schedule requires KG")
    if (
        method == "kg"
        and constraints is not None
        and (
            any(
                idx.ndim != 1
                for idx, _, _ in (
                    *constraints.inequality_constraints,
                    *constraints.equality_constraints,
                )
            )
            or any(not intra for _, intra in constraints.nonlinear_inequality_constraints)
        )
    ):
        raise ValueError("KG future reference requires pointwise input constraints")
    cats = list(variable_space.categorical_dims) if variable_space is not None else None
    excluded = set(context_indices) | {time_dim}
    if variable_space is not None:
        excluded.update(variable_space.integer_dims)
        excluded.update(variable_space.categorical_dims)
    region = trust_region
    if region is not None:
        if region.dim != train_X.shape[-1] - len(excluded) or region.batch_size != q:
            raise ValueError(
                "Trust region dimension and batch size must match continuous decisions"
            )
        if region.restart_triggered:
            raise ValueError("Initial trust region must not require restart")
        if constraints is not None and (
            any(
                idx.ndim != 1
                for idx, _, _ in (
                    *constraints.inequality_constraints,
                    *constraints.equality_constraints,
                )
            )
            or any(not intra for _, intra in constraints.nonlinear_inequality_constraints)
        ):
            raise ValueError("Dynamic trust region requires pointwise input constraints")
    lengths, centers, restarts = [], [], []
    policy = policy or RetrainingPolicy()
    X, Y, A = train_X.clone(), train_Y.clone(), initial_arrivals.clone()
    pending = []
    state = CUSUMState()
    since_reset = 0
    restart_time = None
    candidates, outcomes, counts, scores, actions = [], [], [], [], []
    with torch.random.fork_rng(devices=[X.device.index or 0] if X.is_cuda else []):
        torch.manual_seed(seed)
        for i, (decision, target) in enumerate(zip(decision_times, target_times, strict=True)):
            now, at = float(decision), float(target)
            ready = sorted((r for r in pending if r[0] <= now), key=lambda r: r[0])
            pending = [r for r in pending if r[0] > now]
            for _, residuals, values, reference, generation in ready:
                if region is not None and generation == region.restart_count:
                    region = update_dynamic_trust_region(
                        region,
                        values,
                        reference_value=reference,
                        maximize=maximize,
                        restart_length=trust_region.length,
                    )
                for residual in residuals.tolist():
                    state, _ = state.update(
                        residual, allowance=allowance, threshold=policy.retrain_threshold
                    )
                    since_reset += 1
            score = max(state.positive, state.negative)
            action = retention
            opts = {}
            if retention == "adaptive":
                action = policy.decide(score, observations_since_fit=since_reset)
                if action in ("window_refit", "forget"):
                    opts["max_count"] = window_size
                if action == "forget":
                    opts["half_life"] = half_life
            elif retention == "window":
                opts["max_count"] = window_size
            elif retention == "discount":
                opts["half_life"] = half_life
            elif retention == "restart":
                if i and i % restart_interval == 0:
                    restart_time = now
                if restart_time is not None:
                    eligible = (now >= A) & (X[:, time_dim] >= restart_time)
                    if eligible.any():
                        opts["restart_time"] = restart_time
                    else:
                        opts["max_count"] = q
                        action = "restart_fallback"
            model = make_dynamic_gp(
                X,
                Y,
                decision_time=now,
                time_dim=time_dim,
                available_times=A,
                train_Yvar=torch.full_like(Y, noise_variance),
                time_lengthscale=time_lengthscale,
                cat_dims=cats,
                **opts,
            )
            model.fit(optimizer_kwargs={"options": {"maxiter": fit_steps}})
            model.eval()
            if retention == "adaptive" and action in ("window_refit", "full_refit"):
                state, since_reset = CUSUMState(), 0
            search_context = contexts[i] if forecast_scenarios is None else forecast_scenarios[i, 0]
            fixed = {
                time_dim: at,
                **dict(zip(context_indices, search_context.tolist(), strict=True)),
            }
            for dim, value in fixed.items():
                if not float(bounds[0, dim]) <= value <= float(bounds[1, dim]):
                    raise ValueError("Scheduled time or context is outside bounds")
            if variable_space is not None:
                variable_space.validate_fixed_features(fixed)
            pool = (
                sample_candidate_batches(bounds, num_candidates, 1, seed=seed + i)
                if variable_space is None
                else sample_mixed_candidate_batches(variable_space, num_candidates, seed=seed + i)
            ).squeeze(1)
            for dim, value in fixed.items():
                pool[:, dim] = value
            round_constraints = constraints
            if forecast_scenarios is not None and constraints is not None:
                round_constraints = forecast_candidate_constraints(
                    constraints,
                    tuple(context_indices),
                    forecast_scenarios[i],
                    include_nominal=False,
                )
            global_pool = pool
            search_bounds, search_space = bounds, variable_space
            reference, generation = None, None
            if region is not None:
                feasible = pool
                if round_constraints is not None:
                    feasible = pool[candidate_is_feasible(pool[:, None, :], round_constraints)]
                if not len(feasible):
                    raise ValueError("No feasible trust region center in global candidate pool")
                with torch.no_grad():
                    means = model.posterior(feasible).mean.squeeze(-1)
                    ranking = means
                    if forecast_scenarios is not None:
                        scenario_means = []
                        for scenario in forecast_scenarios[i]:
                            inputs = feasible.clone()
                            inputs[:, list(context_indices)] = scenario
                            scenario_means.append(model.posterior(inputs).mean.squeeze(-1))
                        weights = (
                            torch.ones_like(forecast_scenarios[i, :, 0])
                            if forecast_weights is None
                            else forecast_weights[i]
                        )
                        weights = weights / weights.max()
                        ranking = torch.stack(scenario_means, dim=-1) @ (weights / weights.sum())
                    index = ranking.argmax() if maximize else ranking.argmin()
                    center = feasible[index]
                    reference = float(means[index])
                generation = region.restart_count
                search_bounds = dynamic_trust_region_bounds(
                    center, bounds, length=region.length, fixed_indices=tuple(sorted(excluded))
                )
                if variable_space is not None:
                    search_space = MixedVariableSpace(
                        search_bounds,
                        integer_dims=variable_space.integer_dims,
                        categorical_values=variable_space.categorical_values,
                    )
                pool = (
                    sample_candidate_batches(search_bounds, num_candidates, 1, seed=seed + i)
                    if search_space is None
                    else sample_mixed_candidate_batches(search_space, num_candidates, seed=seed + i)
                ).squeeze(1)
                for dim, value in fixed.items():
                    pool[:, dim] = value
                pool = torch.cat((center.unsqueeze(0), pool))
                lengths.append(region.length)
                centers.append(center.detach())
                restarts.append(generation)
            if method == "ts":
                candidate = select_dynamic_thompson_candidates(
                    model,
                    pool,
                    decision_time=now,
                    target_time=at,
                    time_dim=time_dim,
                    q=q,
                    maximize=maximize,
                    constraints=constraints,
                )
            else:
                acq_options = {}
                if method == "ei":
                    # Pointwise feasible reference; inter-point constraints
                    # cannot define a scalar incumbent without another policy.
                    if constraints is not None:
                        if any(
                            idx.ndim != 1
                            for idx, _, _ in (
                                *constraints.inequality_constraints,
                                *constraints.equality_constraints,
                            )
                        ) or any(
                            not intra for _, intra in constraints.nonlinear_inequality_constraints
                        ):
                            raise ValueError("EI reference requires pointwise input constraints")
                        pool = pool[candidate_is_feasible(pool[:, None, :], round_constraints)]
                    acq_options["reference_X"] = pool
                if method == "kg":
                    future = global_pool.clone()
                    future_fixed = {
                        time_dim: float(lookahead_times[i]),
                        **dict(zip(context_indices, lookahead_contexts[i].tolist(), strict=True)),
                    }
                    for dim, value in future_fixed.items():
                        if not float(bounds[0, dim]) <= value <= float(bounds[1, dim]):
                            raise ValueError("Lookahead context outside bounds")
                        future[:, dim] = value
                    if variable_space is not None:
                        variable_space.validate_fixed_features(future_fixed)
                    if constraints is not None:
                        future = future[candidate_is_feasible(future[:, None, :], constraints)]
                    if not len(future):
                        raise ValueError("No feasible KG future reference in candidate pool")
                    acq = DynamicKnowledgeGradient(
                        model,
                        future,
                        observation_variance=noise_variance,
                        num_fantasies=num_fantasies,
                        maximize=maximize,
                        seed=seed + i,
                    )
                elif method == "ei" and forecast_scenarios is not None:
                    acq = make_forecast_logei(
                        model,
                        pool,
                        tuple(context_indices),
                        forecast_scenarios[i],
                        weights=None if forecast_weights is None else forecast_weights[i],
                        q=q,
                        maximize=maximize,
                        seed=seed + i,
                    )
                else:
                    acq = make_dynamic_acquisition(
                        model,
                        method=method,
                        q=q,
                        beta=beta,
                        maximize=maximize,
                        sampler=SobolQMCNormalSampler(torch.Size([32]), seed=seed + i),
                        **acq_options,
                    )
                    if forecast_scenarios is not None:
                        acq = ForecastAwareAcquisition(
                            acq,
                            tuple(context_indices),
                            forecast_scenarios[i],
                            weights=None if forecast_weights is None else forecast_weights[i],
                        )
                candidate, _ = optimize_acqf_at_time(
                    acq,
                    search_bounds,
                    decision_time=now,
                    target_time=at,
                    time_dim=time_dim,
                    context_indices=context_indices,
                    context=search_context,
                    q=q,
                    optimizer="sobol",
                    variable_space=search_space,
                    constraints=round_constraints,
                    raw_samples=num_candidates,
                    seed=seed + i,
                )
            if forecast_scenarios is not None:
                candidate = candidate.clone()
                candidate[:, list(context_indices)] = contexts[i]
                if variable_space is not None:
                    variable_space.validate_fixed_features(
                        dict(zip(context_indices, contexts[i].tolist(), strict=True))
                    )
                if ((candidate < bounds[0]) | (candidate > bounds[1])).any():
                    raise ValueError("Realized context outside bounds")
                if region is not None:
                    with torch.no_grad():
                        realized_center = center.clone()
                        realized_center[list(context_indices)] = contexts[i]
                        reference = float(model.posterior(realized_center[None]).mean.squeeze())
            with torch.no_grad():
                posterior = model.posterior(candidate)
                mean = posterior.mean[:, 0]
                variance = posterior.variance[:, 0] + noise_variance
            observed = evaluate(candidate.detach().clone())
            if (
                observed.shape != (q, 1)
                or observed.dtype != X.dtype
                or observed.device != X.device
                or not torch.isfinite(observed).all()
            ):
                raise ValueError("Evaluation must return finite aligned (q, 1) outcomes")
            observed = observed.detach()
            residuals = ((observed[:, 0] - mean) / variance.sqrt()).detach()
            pending.append((float(arrivals[i]), residuals, observed, reference, generation))
            X = torch.cat((X, candidate.detach()))
            Y = torch.cat((Y, observed))
            A = torch.cat((A, arrivals[i].expand(q)))
            candidates.append(candidate.detach())
            outcomes.append(observed)
            counts.append(len(model.raw_train_X))
            scores.append(score)
            actions.append(action)
    return DynamicBOResult(
        torch.stack(candidates),
        torch.stack(outcomes),
        decision_times.clone(),
        target_times.clone(),
        arrivals.clone(),
        torch.tensor(counts, device=X.device),
        X.new_tensor(scores),
        tuple(actions),
        X.new_tensor(lengths) if trust_region is not None else None,
        torch.stack(centers) if trust_region is not None else None,
        torch.tensor(restarts, device=X.device) if trust_region is not None else None,
    )
