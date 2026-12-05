"""Joint intervention improvement at an exogenous future evaluation time."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import isfinite, log

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.causal.intervention import HardIntervention
from robotorchan.causal.temporal import TemporalGPStructuralCausalModel
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.temporal.cost import TemporalScenarioCost


class TemporalCausalLogEI(AcquisitionFunction):
    """Log of MC joint improvement under one common intervention set.

    Uses propagated SCM samples, not a fabricated Gaussian posterior.
    The reference is a common target-time interventional outcome scale.
    Explicit pending interventions must share target time and context.
    No cross-time pending observations or state transitions are modeled.
    """

    requires_derivative_free = True

    def __init__(
        self,
        scm: TemporalGPStructuralCausalModel,
        *,
        intervention_nodes: Sequence[str],
        outcome: str,
        target_time: float,
        best_f: float,
        maximize: bool = True,
        mc_samples: int = 128,
        seed: int = 0,
        context: Mapping[str, float] | None = None,
        mask: Tensor | None = None,
        pending_interventions: Sequence[HardIntervention] = (),
    ) -> None:
        super().__init__(model=None)
        if not isinstance(scm, TemporalGPStructuralCausalModel):
            raise TypeError("Expected a temporal GP-SCM")
        if isinstance(intervention_nodes, (str, bytes)):
            raise TypeError("Intervention nodes must be an ordered sequence")
        nodes = tuple(intervention_nodes)
        if (
            not nodes
            or len(set(nodes)) != len(nodes)
            or not set(nodes).issubset(scm.graph.nodes)
            or outcome not in scm.graph.nodes
            or outcome in nodes
        ):
            raise ValueError("Expected known non-outcome intervention nodes")
        if (
            not isfinite(target_time)
            or target_time < scm.decision_time
            or not isfinite(best_f)
            or type(mc_samples) is not int
            or mc_samples < 1
            or type(seed) is not int
            or seed < 0
        ):
            raise ValueError("Invalid target time, improvement reference or MC settings")
        _ = scm.mechanisms
        self.scm = scm
        self.nodes = nodes
        self.outcome = outcome
        self.target_time = target_time
        self.best_f = best_f
        self.maximize = maximize
        self.mc_samples = mc_samples
        self.seed = seed
        self.context = scm.validate_context(context, nodes, outcome)
        if mask is not None and (
            mask.ndim != 2
            or mask.shape[1] != len(nodes)
            or mask.dtype != torch.bool
            or mask.device != scm.device
            or not mask.any(-1).all()
            or not len(mask)
        ):
            raise ValueError("Invalid intervention mask")
        self.register_buffer("mask", None if mask is None else mask.detach().clone())
        self.register_buffer("marker", torch.empty(0, dtype=scm.dtype, device=scm.device))
        pending = tuple(pending_interventions)
        if any(
            not isinstance(item, HardIntervention) or not set(item.values).issubset(nodes)
            for item in pending
        ):
            raise ValueError("Pending interventions must use configured action nodes")
        pending_values = torch.tensor(
            [[item.values.get(node, 0.0) for node in nodes] for item in pending],
            dtype=scm.dtype,
            device=scm.device,
        ).reshape(len(pending), len(nodes))
        pending_mask = torch.tensor(
            [[node in item.values for node in nodes] for item in pending],
            dtype=torch.bool,
            device=scm.device,
        ).reshape(len(pending), len(nodes))
        self.register_buffer("pending_values", pending_values)
        self.register_buffer("pending_mask", pending_mask)

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None:
            raise NotImplementedError("Use explicit same-time pending_interventions, not X_pending")
        super().set_X_pending(None)

    def forward(self, X: Tensor) -> Tensor:
        if X.ndim < 2 or X.shape[-2] < 1 or X.shape[-1] != len(self.nodes):
            raise ValueError("Expected [..., q, intervention_dim] candidates")
        if X.dtype != self.marker.dtype or X.device != self.marker.device:
            raise ValueError("Candidate dtype and device must match the SCM")
        if self.mask is not None and self.mask.shape != X.shape[-2:]:
            raise ValueError("Candidate shape must match intervention mask")
        flat = X.reshape(-1, X.shape[-2], X.shape[-1])
        results = []
        devices = [self.scm.device] if self.scm.device.type == "cuda" else []
        # Reset the MC stream per candidate batch so candidate ranking does
        # not depend on the optimizer's t-batch partition or candidate order.
        for candidate in flat:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.seed)
                kwargs = dict(
                    intervention_nodes=self.nodes,
                    outcome=self.outcome,
                    target_time=self.target_time,
                    sample_shape=torch.Size([self.mc_samples]),
                    context=self.context,
                )
                if len(self.pending_values):
                    mask = (
                        torch.ones_like(candidate, dtype=torch.bool)
                        if self.mask is None
                        else self.mask
                    )
                    joint = torch.cat((self.pending_values, candidate), dim=0)
                    joint_mask = torch.cat((self.pending_mask, mask), dim=0)
                    samples = self.scm.sample_masked_interventions(joint, joint_mask, **kwargs)
                elif self.mask is None:
                    samples = self.scm.sample_interventions(candidate, **kwargs)
                else:
                    samples = self.scm.sample_masked_interventions(candidate, self.mask, **kwargs)
            improvement = samples - self.best_f if self.maximize else self.best_f - samples
            n_pending = len(self.pending_values)
            gain = improvement[..., n_pending:].clamp_min(0).amax(-1)
            if n_pending:
                gain = (gain - improvement[..., :n_pending].clamp_min(0).amax(-1)).clamp_min(0)
            ei = gain.mean()
            results.append(ei.clamp_min(torch.finfo(ei.dtype).tiny).log())
        return torch.stack(results).reshape(X.shape[:-2])


@dataclass(frozen=True)
class TemporalCausalProposal:
    """One intervention batch, with costs for all q evaluations."""

    interventions: tuple[HardIntervention, ...]
    target_time: float
    log_expected_improvement: float
    total_cost: float
    ranking_score: float
    reservation_cost: float | None = None


def propose_temporal_causal_batch(
    scm: TemporalGPStructuralCausalModel,
    intervention_sets: Sequence[Sequence[str]],
    bounds: Mapping[str, tuple[float, float]],
    *,
    outcome: str,
    target_time: float,
    best_f: float,
    q: int = 1,
    maximize: bool = True,
    intervention_costs: Mapping[frozenset[str], float] | None = None,
    budget: float | None = None,
    raw_samples: int = 32,
    mc_samples: int = 128,
    seed: int = 0,
    context: Mapping[str, float] | None = None,
    mixed_sets: bool = False,
    max_assignments: int = 256,
    scenario_cost: TemporalScenarioCost | None = None,
    pending_interventions: Sequence[HardIntervention] = (),
) -> TemporalCausalProposal:
    """Search each shared intervention set using joint Sobol candidate batches.

    Costs are constant per evaluation and additive across q. All sets share
    the caller's target-time reference. The optional budget is a scalar
    limit, not a mutable ledger. With mixed_sets, enumerate ordered set
    assignments and optimize only active intervention coordinates.
    Scenario costs replace constant set costs and receive inputs ordered as
    time followed by all intervention nodes in first-appearance order.
    Their paid mask has one column per experiment, not per action node;
    inactive action coordinates are NaN. Rank by expected cost and filter
    by reservation cost. The callback must be deterministic for fixed inputs.
    Pending interventions must share target time and context; their costs
    are excluded from new-batch costs. Pass the remaining unreserved budget.
    """
    if type(q) is not int or q < 1 or type(raw_samples) is not int or raw_samples < 1:
        raise ValueError("q and raw_samples must be positive integers")
    if budget is not None and (not isfinite(budget) or budget <= 0):
        raise ValueError("Budget must be finite and positive")
    groups = []
    seen = set()
    for raw in intervention_sets:
        if isinstance(raw, (str, bytes)):
            raise TypeError("Each intervention set must be a sequence")
        nodes = tuple(raw)
        key = frozenset(nodes)
        if not nodes or len(key) != len(nodes) or key in seen:
            raise ValueError("Intervention sets must be nonempty and unique")
        if outcome in key or not key.issubset(scm.graph.nodes):
            raise ValueError("Intervention sets must contain known non-outcome nodes")
        seen.add(key)
        groups.append(nodes)
    if not groups or set(bounds) != set().union(*seen):
        raise ValueError("Bounds must cover exactly the candidate intervention nodes")
    for low, high in bounds.values():
        if not isfinite(low) or not isfinite(high) or low >= high:
            raise ValueError("Bounds must be finite and increasing")
    if scenario_cost is not None and intervention_costs is not None:
        raise ValueError("Specify either scenario_cost or intervention_costs")
    if scenario_cost is not None and not isinstance(scenario_cost, TemporalScenarioCost):
        raise TypeError("Expected a TemporalScenarioCost")
    costs = dict(intervention_costs or {})
    if set(costs) - seen or any(not isfinite(c) or c <= 0 for c in costs.values()):
        raise ValueError("Costs must be positive and identify configured sets")
    all_nodes = tuple(dict.fromkeys(node for nodes in groups for node in nodes))
    scm.validate_context(context, all_nodes, outcome)
    if type(max_assignments) is not int or max_assignments < 1:
        raise ValueError("max_assignments must be a positive integer")
    if mixed_sets or scenario_cost is not None or pending_interventions:
        count = len(groups) ** q if mixed_sets else len(groups)
        if count > max_assignments:
            raise ValueError("Intervention assignments exceed max_assignments")
        return _propose_mixed_sets(
            scm,
            groups,
            all_nodes,
            bounds,
            outcome=outcome,
            target_time=target_time,
            best_f=best_f,
            q=q,
            maximize=maximize,
            costs=costs,
            budget=budget,
            raw_samples=raw_samples,
            mc_samples=mc_samples,
            seed=seed,
            context=context,
            mixed_sets=mixed_sets,
            scenario_cost=scenario_cost,
            pending_interventions=pending_interventions,
        )
    selected = None
    for nodes in groups:
        cost = q * float(costs.get(frozenset(nodes), 1.0))
        if not isfinite(cost):
            raise ValueError("Total cost must be finite")
        if budget is not None and cost > budget:
            continue
        acquisition = TemporalCausalLogEI(
            scm,
            intervention_nodes=nodes,
            outcome=outcome,
            target_time=target_time,
            best_f=best_f,
            maximize=maximize,
            mc_samples=mc_samples,
            seed=seed,
            context=context,
        )
        limits = torch.tensor(
            [bounds[node] for node in nodes], dtype=scm.dtype, device=scm.device
        ).T.contiguous()
        candidate, value = optimize_acqf(
            acquisition, limits, q=q, optimizer="sobol", raw_samples=raw_samples, seed=seed
        )
        native = float(value.item())
        if not isfinite(native):
            raise ValueError("Non-finite intervention acquisition value")
        interventions = tuple(
            HardIntervention(dict(zip(nodes, row.tolist(), strict=True))) for row in candidate
        )
        result = TemporalCausalProposal(
            interventions, target_time, native, cost, native - log(cost)
        )
        if selected is None or result.ranking_score > selected.ranking_score:
            selected = result
    if selected is None:
        raise ValueError("No affordable intervention set")
    return selected


def _propose_mixed_sets(
    scm: TemporalGPStructuralCausalModel,
    groups: Sequence[tuple[str, ...]],
    all_nodes: tuple[str, ...],
    bounds: Mapping[str, tuple[float, float]],
    *,
    outcome: str,
    target_time: float,
    best_f: float,
    q: int,
    maximize: bool,
    costs: Mapping[frozenset[str], float],
    budget: float | None,
    raw_samples: int,
    mc_samples: int,
    seed: int,
    context: Mapping[str, float] | None,
    mixed_sets: bool,
    scenario_cost: TemporalScenarioCost | None,
    pending_interventions: Sequence[HardIntervention],
) -> TemporalCausalProposal:
    selected = None
    limits = torch.tensor(
        [bounds[node] for node in all_nodes], dtype=scm.dtype, device=scm.device
    ).T.contiguous()
    assignments = product(groups, repeat=q) if mixed_sets else ((g,) * q for g in groups)
    for assignment in assignments:
        cost = sum(float(costs.get(frozenset(nodes), 1.0)) for nodes in assignment)
        if not isfinite(cost):
            raise ValueError("Total cost must be finite")
        if scenario_cost is None and budget is not None and cost > budget:
            continue
        mask = torch.tensor(
            [[node in nodes for node in all_nodes] for nodes in assignment],
            dtype=torch.bool,
            device=scm.device,
        )
        acquisition = TemporalCausalLogEI(
            scm,
            intervention_nodes=all_nodes,
            outcome=outcome,
            target_time=target_time,
            best_f=best_f,
            maximize=maximize,
            mc_samples=mc_samples,
            seed=seed,
            context=context,
            mask=mask,
            pending_interventions=pending_interventions,
        )
        # Draw only active coordinates; unused entries do not consume
        # Sobol dimensions and are not returned as intervention values.
        active_limits = limits[:, None, :].expand(2, q, len(all_nodes))[:, mask]
        engine = torch.quasirandom.SobolEngine(int(mask.sum()), scramble=True, seed=seed)
        unit = engine.draw(raw_samples, dtype=scm.dtype).to(scm.device)
        active = active_limits[0] + unit * (active_limits[1] - active_limits[0])
        candidates = limits.new_zeros((raw_samples, q, len(all_nodes)))
        candidates[:, mask] = active
        with torch.no_grad():
            expected = candidates.new_full((raw_samples,), cost)
            reservation = expected.clone()
            if scenario_cost is not None:
                timed = torch.cat(
                    (
                        candidates.new_full((raw_samples, q, 1), target_time),
                        candidates.masked_fill(~mask, torch.nan),
                    ),
                    dim=-1,
                )
                paid = torch.ones((q, 1), dtype=torch.bool, device=scm.device)
                estimate = scenario_cost(timed, paid)
                expected, reservation = estimate.expected, estimate.reservation
            if (
                not torch.isfinite(expected).all()
                or not torch.isfinite(reservation).all()
                or (expected <= 0).any()
            ):
                raise ValueError("Invalid aggregate intervention costs")
            feasible = torch.ones_like(expected, dtype=torch.bool)
            if budget is not None:
                feasible = reservation <= budget
            if not feasible.any():
                continue
            indices = feasible.nonzero(as_tuple=True)[0]
            values = acquisition(candidates[indices])
            if not torch.isfinite(values).all():
                raise ValueError("Non-finite intervention acquisition value")
            scores = values - expected[indices].log()
            local = int(scores.argmax())
            index = int(indices[local])
        candidate = candidates[index]
        native = float(values[local])
        cost = float(expected[index])
        interventions = tuple(
            HardIntervention({node: float(row[all_nodes.index(node)]) for node in nodes})
            for nodes, row in zip(assignment, candidate, strict=True)
        )
        result = TemporalCausalProposal(
            interventions,
            target_time,
            native,
            cost,
            native - log(cost),
            reservation_cost=float(reservation[index]),
        )
        if selected is None or result.ranking_score > selected.ranking_score:
            selected = result
    if selected is None:
        raise ValueError("No affordable intervention set")
    return selected
