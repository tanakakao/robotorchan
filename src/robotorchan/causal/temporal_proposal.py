"""Joint intervention improvement at an exogenous future evaluation time."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, log

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.causal.intervention import HardIntervention
from robotorchan.causal.temporal import TemporalGPStructuralCausalModel
from robotorchan.optim.dispatch import optimize_acqf


class TemporalCausalLogEI(AcquisitionFunction):
    """Log of MC joint improvement under one common intervention set.

    Uses propagated SCM samples, not a fabricated Gaussian posterior.
    The reference is a common target-time interventional outcome scale.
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
        self.register_buffer("marker", torch.empty(0, dtype=scm.dtype, device=scm.device))

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None:
            raise NotImplementedError("Temporal causal pending improvement is not supported")
        super().set_X_pending(None)

    def forward(self, X: Tensor) -> Tensor:
        if X.ndim < 2 or X.shape[-2] < 1 or X.shape[-1] != len(self.nodes):
            raise ValueError("Expected [..., q, intervention_dim] candidates")
        if X.dtype != self.marker.dtype or X.device != self.marker.device:
            raise ValueError("Candidate dtype and device must match the SCM")
        flat = X.reshape(-1, X.shape[-2], X.shape[-1])
        results = []
        devices = [self.scm.device] if self.scm.device.type == "cuda" else []
        # Reset the MC stream per candidate batch so candidate ranking does
        # not depend on the optimizer's t-batch partition or candidate order.
        for candidate in flat:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.seed)
                samples = self.scm.sample_interventions(
                    candidate,
                    intervention_nodes=self.nodes,
                    outcome=self.outcome,
                    target_time=self.target_time,
                    sample_shape=torch.Size([self.mc_samples]),
                )
            improvement = samples - self.best_f if self.maximize else self.best_f - samples
            ei = improvement.clamp_min(0).amax(-1).mean()
            results.append(ei.clamp_min(torch.finfo(ei.dtype).tiny).log())
        return torch.stack(results).reshape(X.shape[:-2])


@dataclass(frozen=True)
class TemporalCausalProposal:
    """One shared-set batch, with costs for all q evaluations."""

    interventions: tuple[HardIntervention, ...]
    target_time: float
    log_expected_improvement: float
    total_cost: float
    ranking_score: float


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
) -> TemporalCausalProposal:
    """Search each shared intervention set using joint Sobol candidate batches.

    Costs are constant per evaluation and additive across q. All sets share
    the caller's target-time reference. The optional budget is a scalar
    limit, not a mutable ledger. No mixed sets within a batch are proposed.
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
    costs = dict(intervention_costs or {})
    if set(costs) - seen or any(not isfinite(c) or c <= 0 for c in costs.values()):
        raise ValueError("Costs must be positive and identify configured sets")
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
