"""Finite-pool dynamic multi-region search with joint posterior allocation."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from botorch.acquisition.acquisition import AcquisitionFunction, OneShotAcquisitionFunction
from botorch.models.model import Model
from torch import Tensor

from robotorchan.optim.backends.sampling import (
    sample_candidate_batches,
    sample_mixed_candidate_batches,
)
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.constraints.evaluation import candidate_is_feasible
from robotorchan.optim.constraints.validation import validate_candidate_constraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.trust_region.dynamic import dynamic_trust_region_bounds
from robotorchan.optim.trust_region.dynamic_multi import DynamicMultiRegionState


@dataclass(frozen=True)
class DynamicRegionProposal:
    """Selected region-local batch and its same-time reference."""

    region_index: int
    candidates: Tensor
    reference_value: float
    centers: Tensor
    local_bounds: Tensor
    sampled_score: Tensor


def propose_dynamic_multi_region(
    model: Model,
    state: DynamicMultiRegionState,
    bounds: Tensor,
    *,
    decision_time: float,
    target_time: float,
    time_dim: int = 0,
    context_indices: tuple[int, ...] = (),
    context: Tensor | None = None,
    variable_space: MixedVariableSpace | None = None,
    constraints: CandidateConstraints | None = None,
    forecast_scenarios: Tensor | None = None,
    forecast_weights: Tensor | None = None,
    previous_centers: Tensor | None = None,
    previous_generations: tuple[int, ...] | None = None,
    excluded_X: Tensor | None = None,
    num_candidates: int = 64,
    seed: int = 0,
    maximize: bool = True,
    acquisition_factory: Callable[[int, int], AcquisitionFunction] | None = None,
) -> DynamicRegionProposal:
    """Select one whole region-local batch using a shared posterior draw.

    Centers are target-time posterior mean optima in nearest-center
    partitions of a global feasible pool. New or restarted regions are
    seeded by farthest-point separation in normalized continuous space.
    All regions compete using the mean sampled utility of their best
    distinct local batch. This is not the original pointwise TuRBO-m
    allocation rule: whole batches preserve region-local update contracts.
    Forecast scenarios use weighted joint latent draws and all-scenario
    pointwise feasibility. Context is a representative fixed input.
    An optional acquisition factory ranks actual joint batches rather than
    posterior samples. Its outputs must share a utility scale across regions;
    forecast aggregation, if needed, belongs to the factory.
    """
    if (
        bounds.ndim != 2
        or bounds.shape[0] != 2
        or not bounds.is_floating_point()
        or not torch.isfinite(bounds).all()
        or not (bounds[1] > bounds[0]).all()
        or model.num_outputs != 1
    ):
        raise ValueError("Expected finite bounds and a scalar model")
    if (
        not math.isfinite(decision_time)
        or not math.isfinite(target_time)
        or target_time < decision_time
        or (state.clock is not None and decision_time < state.clock)
        or type(num_candidates) is not int
        or num_candidates < max(region.batch_size for region in state.regions)
    ):
        raise ValueError("Invalid temporal clocks or candidate budget")
    d = bounds.shape[-1]
    fixed = (time_dim, *context_indices)
    if len(set(fixed)) != len(fixed) or any(type(i) is not int or not 0 <= i < d for i in fixed):
        raise ValueError("Invalid fixed dimensions")
    if context is None:
        context = bounds.new_empty(0)
    if (
        context.shape != (len(context_indices),)
        or context.dtype != bounds.dtype
        or context.device != bounds.device
        or not torch.isfinite(context).all()
    ):
        raise ValueError("Expected aligned context")
    values = torch.cat((bounds.new_tensor([target_time]), context))
    if ((values < bounds[0, list(fixed)]) | (values > bounds[1, list(fixed)])).any():
        raise ValueError("Fixed coordinates outside bounds")
    structured = ()
    if variable_space is not None:
        if (
            not torch.equal(variable_space.bounds, bounds)
            or time_dim not in variable_space.continuous_dims
        ):
            raise ValueError("Invalid variable space or time coordinate")
        variable_space.validate_fixed_features(dict(zip(fixed, values.tolist(), strict=True)))
        structured = variable_space.integer_dims + variable_space.categorical_dims
    scenarios = forecast_scenarios
    weights = forecast_weights
    if scenarios is None:
        if weights is not None:
            raise ValueError("Forecast weights require scenarios")
    else:
        if (
            not context_indices
            or scenarios.ndim != 2
            or not len(scenarios)
            or scenarios.shape[1] != len(context_indices)
            or scenarios.dtype != bounds.dtype
            or scenarios.device != bounds.device
            or not torch.isfinite(scenarios).all()
            or not torch.equal(context, scenarios[0])
        ):
            raise ValueError("Expected aligned forecast scenarios and first-scenario context")
        dims = list(context_indices)
        if ((scenarios < bounds[0, dims]) | (scenarios > bounds[1, dims])).any():
            raise ValueError("Forecast context outside bounds")
        if variable_space is not None:
            for scenario in scenarios:
                variable_space.validate_fixed_features(
                    dict(zip(context_indices, scenario.tolist(), strict=True))
                )
        if weights is None:
            weights = bounds.new_ones(len(scenarios))
        if (
            weights.shape != (len(scenarios),)
            or weights.dtype != bounds.dtype
            or weights.device != bounds.device
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("Expected finite nonnegative forecast weights with positive mass")
        weights = weights / weights.max()
        weights = weights / weights.sum()

    def scenario_inputs(points: Tensor, scenario: Tensor) -> Tensor:
        inputs = points.clone()
        inputs[:, list(context_indices)] = scenario
        return inputs

    held = tuple(sorted(set(fixed) | set(structured)))
    active = [i for i in range(d) if i not in held]
    if not active or any(region.dim != len(active) for region in state.regions):
        raise ValueError("Region dimension must match continuous decisions")
    if constraints is not None:
        if any(
            idx.ndim != 1
            for idx, _, _ in (
                *constraints.inequality_constraints,
                *constraints.equality_constraints,
            )
        ) or any(
            not intra
            for _, intra in (
                *constraints.nonlinear_inequality_constraints,
                *constraints.nonlinear_equality_constraints,
            )
        ):
            raise ValueError("Multi-region search requires pointwise constraints")
        validate_candidate_constraints(constraints, bounds=bounds, q=1)
    if excluded_X is not None and (
        excluded_X.ndim != 2
        or excluded_X.shape[-1] != d
        or excluded_X.dtype != bounds.dtype
        or excluded_X.device != bounds.device
        or not torch.isfinite(excluded_X).all()
    ):
        raise ValueError("Expected aligned exclusion history")

    def pool(local: Tensor, sample_seed: int) -> Tensor:
        if variable_space is None:
            points = sample_candidate_batches(local, num_candidates, 1, seed=sample_seed)
        else:
            space = MixedVariableSpace(
                local,
                integer_dims=variable_space.integer_dims,
                categorical_values=variable_space.categorical_values,
            )
            points = sample_mixed_candidate_batches(space, num_candidates, seed=sample_seed)
        points = points.squeeze(1)
        points[:, list(fixed)] = values
        if constraints is not None:
            if scenarios is None:
                points = points[candidate_is_feasible(points[:, None, :], constraints)]
            else:
                feasible = torch.ones(len(points), dtype=torch.bool, device=points.device)
                for scenario in scenarios:
                    feasible &= candidate_is_feasible(
                        scenario_inputs(points, scenario)[:, None, :], constraints
                    )
                points = points[feasible]
        return torch.unique(points, dim=0)

    global_pool = pool(bounds, seed)
    m = len(state.regions)
    if len(global_pool) < m:
        raise ValueError("Not enough feasible global center candidates")
    widths = bounds[1, active] - bounds[0, active]
    normalized = (global_pool[:, active] - bounds[0, active]) / widths
    with torch.no_grad():
        if scenarios is None:
            means = model.posterior(global_pool).mean.squeeze(-1)
        else:
            means = torch.stack(
                [
                    model.posterior(scenario_inputs(global_pool, scenario)).mean.squeeze(-1)
                    for scenario in scenarios
                ]
            )
            means = (means * weights[:, None]).sum(0)
    if means.shape != (len(global_pool),) or not torch.isfinite(means).all():
        raise ValueError("Expected finite scalar posterior means")
    ranking = means if maximize else -means
    generations = tuple(region.restart_count for region in state.regions)
    if (previous_centers is None) != (previous_generations is None):
        raise ValueError("Previous centers and generations must be supplied together")
    if previous_centers is not None and (
        previous_centers.shape != (m, d)
        or previous_centers.dtype != bounds.dtype
        or previous_centers.device != bounds.device
        or not torch.isfinite(previous_centers).all()
        or len(previous_generations) != m
    ):
        raise ValueError("Invalid previous centers or generations")
    anchors = {}
    if previous_centers is not None:
        for i, generation in enumerate(generations):
            if generation == previous_generations[i]:
                anchors[i] = (previous_centers[i, active] - bounds[0, active]) / widths
    for i in range(m):
        if i in anchors:
            continue
        if not anchors:
            index = ranking.argmax()
        else:
            distances = torch.cdist(normalized, torch.stack(list(anchors.values()))).amin(-1)
            index = distances.argmax()
        anchors[i] = normalized[index]
    distances = torch.cdist(normalized, torch.stack([anchors[i] for i in range(m)]))
    # Select within each nearest-anchor partition, with distinct fallback
    # centers for empty partitions or coincident anchors.
    partition = distances.argmin(-1)
    selected = []
    for i in range(m):
        available = torch.ones(len(global_pool), dtype=torch.bool, device=bounds.device)
        if selected:
            available[selected] = False
        eligible = available & (partition == i)
        if eligible.any():
            index = ranking.masked_fill(~eligible, -torch.inf).argmax()
        else:
            index = distances[:, i].masked_fill(~available, torch.inf).argmin()
        selected.append(int(index))
    centers = global_pool[selected]
    boxes = torch.stack(
        [
            dynamic_trust_region_bounds(center, bounds, length=region.length, fixed_indices=held)
            for center, region in zip(centers, state.regions, strict=True)
        ]
    )
    pools = []
    for i, box in enumerate(boxes):
        points = torch.unique(torch.cat((pool(box, seed + i + 1), centers[i : i + 1])), dim=0)
        if excluded_X is not None and len(excluded_X):
            decisions = [j for j in range(d) if j not in context_indices]
            duplicate = (
                (points[:, None, decisions] == excluded_X[None, :, decisions]).all(-1).any(-1)
            )
            points = points[~duplicate]
        pools.append(points)
    if not any(len(p) >= r.batch_size for p, r in zip(pools, state.regions, strict=True)):
        raise ValueError("No region has enough feasible distinct candidates")
    if acquisition_factory is not None:
        best = None
        for i, (points, region) in enumerate(zip(pools, state.regions, strict=True)):
            q = region.batch_size
            if len(points) < q:
                continue
            acquisition = acquisition_factory(i, q)
            if isinstance(acquisition, OneShotAcquisitionFunction):
                raise NotImplementedError(
                    "Multi-region search does not support one-shot acquisitions"
                )
            generator = torch.Generator(device=points.device).manual_seed(seed + i)
            indices = torch.stack(
                [
                    torch.randperm(len(points), generator=generator, device=points.device)[:q]
                    for _ in range(num_candidates)
                ]
            )
            batches = points[indices]
            with torch.no_grad():
                scores = acquisition(batches)
            if scores.shape != (len(batches),) or not torch.isfinite(scores).all():
                raise ValueError("Expected finite scalar acquisition per joint batch")
            index = scores.argmax()
            score = scores[index]
            if best is None or score > best.sampled_score:
                best = DynamicRegionProposal(
                    i, batches[index], float(means[selected[i]]), centers, boxes, score
                )
        return best
    # Evaluate a single joint draw over the union, including overlapping
    # pools only once so identical points have identical sampled utility.
    union, inverse = torch.unique(torch.cat(pools), dim=0, return_inverse=True)
    with torch.random.fork_rng(devices=[bounds.device.index or 0] if bounds.is_cuda else []):
        torch.manual_seed(seed)
        with torch.no_grad():
            if scenarios is None:
                draw = model.posterior(union).rsample(torch.Size([1])).reshape(-1)
            else:
                joint = torch.cat([scenario_inputs(union, scenario) for scenario in scenarios])
                unique, mapping = torch.unique(joint, dim=0, return_inverse=True)
                samples = model.posterior(unique).rsample(torch.Size([1])).reshape(-1)
                draw = (samples[mapping].reshape(len(scenarios), -1) * weights[:, None]).sum(0)
    if draw.shape != (len(union),) or not torch.isfinite(draw).all():
        raise ValueError("Expected finite joint posterior draw")
    signed = draw if maximize else -draw
    best = None
    offset = 0
    for i, (points, region) in enumerate(zip(pools, state.regions, strict=True)):
        scores = signed[inverse[offset : offset + len(points)]]
        offset += len(points)
        if len(points) < region.batch_size:
            continue
        top = scores.topk(region.batch_size)
        score = top.values.mean()
        if best is None or score > best.sampled_score:
            best = DynamicRegionProposal(
                i, points[top.indices], float(means[selected[i]]), centers, boxes, score
            )
    return best
