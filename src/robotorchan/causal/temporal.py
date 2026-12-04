"""Time-indexed known-DAG GP-SCM with exogenous evaluation clocks."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

import torch
from gpytorch.kernels import MaternKernel, ScaleKernel
from torch import Tensor

from robotorchan.causal.data import CausalObservation
from robotorchan.causal.gp_scm import GPStructuralCausalModel
from robotorchan.causal.graph import CausalGraph
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.kernels import TemporalKernelKind, make_temporal_kernel


@dataclass(frozen=True)
class TemporalCausalObservation:
    """A causal record whose complete observed values arrive together."""

    observation: CausalObservation
    evaluation_time: float
    arrival_time: float

    def __post_init__(self) -> None:
        if not isinstance(self.observation, CausalObservation):
            raise TypeError("Expected a CausalObservation")
        if (
            not isfinite(self.evaluation_time)
            or not isfinite(self.arrival_time)
            or self.arrival_time < self.evaluation_time
        ):
            raise ValueError("Arrival must be finite and no earlier than evaluation")


class TemporalGPStructuralCausalModel:
    """Known-DAG SCM indexed by exogenous time, not a state-transition SCM.

    Each original mechanism, including each original root, has time as an
    additional parent. Fit uses only arrived records; interventions on a
    node exclude that record from its own mechanism, not its descendants.
    Native GP conditional mechanisms are reused through an augmented DAG.
    The time root is always fixed during sampling and is never an action.
    All nodes share the record's evaluation and arrival times.
    """

    def __init__(
        self,
        graph: CausalGraph,
        observations: Iterable[TemporalCausalObservation],
        *,
        decision_time: float,
        time_node: str = "__time__",
        temporal_kernel: TemporalKernelKind = "exponential",
        temporal_kernel_options: Mapping[str, Any] | None = None,
        dtype: torch.dtype = torch.double,
        device: torch.device | str | None = None,
    ) -> None:
        if not isinstance(graph, CausalGraph):
            raise TypeError("Expected a CausalGraph")
        if not isinstance(time_node, str) or not time_node or time_node in graph.nodes:
            raise ValueError("Time node must be a new nonempty node name")
        if not isfinite(decision_time):
            raise ValueError("Decision time must be finite")
        self.graph = graph
        self.decision_time = float(decision_time)
        self.time_node = time_node
        augmented = CausalGraph(
            {time_node: (), **{node: (time_node, *graph.parents_of(node)) for node in graph.nodes}}
        )
        resolved = []
        for record in observations:
            if not isinstance(record, TemporalCausalObservation):
                raise TypeError("Expected TemporalCausalObservation records")
            if record.arrival_time > decision_time:
                continue
            observation = record.observation
            if set(observation.values) - set(graph.nodes):
                raise ValueError("Observed nodes must belong to the original graph")
            resolved.append(
                CausalObservation(
                    {time_node: float(record.evaluation_time), **observation.values},
                    intervention=observation.intervention,
                )
            )
        if not resolved:
            raise ValueError("No arrived causal observations")
        options = dict(temporal_kernel_options or {})
        if "time_dim" in options or "batch_shape" in options:
            raise ValueError("Temporal mechanism time coordinate and batch shape are fixed")
        make_temporal_kernel(temporal_kernel, time_dim=0, **options)

        def factory(node: str, X: Tensor, Y: Tensor) -> SingleTaskGP:
            covariance = make_temporal_kernel(temporal_kernel, time_dim=0, **options)
            dims = tuple(range(1, X.shape[-1]))
            if dims:
                spatial = MaternKernel(nu=2.5, active_dims=dims, ard_num_dims=len(dims))
                temporal = (
                    covariance.base_kernel if isinstance(covariance, ScaleKernel) else covariance
                )
                covariance = ScaleKernel(spatial * temporal)
            return SingleTaskGP(X, Y, covar_module=covariance.to(X))

        self.model = GPStructuralCausalModel(
            augmented, resolved, mechanism_factory=factory, dtype=dtype, device=device
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def mechanisms(self):
        """Native GP mechanisms; time is the first input coordinate."""
        return self.model.mechanisms

    def fit(self, *, optimizer_kwargs: dict[str, Any] | None = None) -> None:
        self.model.fit(optimizer_kwargs=optimizer_kwargs)

    def sample_interventions(
        self,
        X: Tensor,
        *,
        intervention_nodes: Sequence[str],
        outcome: str,
        target_time: float,
        sample_shape: torch.Size | None = None,
        observation_noise: bool = False,
        context: Mapping[str, float] | None = None,
    ) -> Tensor:
        """Sample at a fixed future time, preserving candidate and sample axes.

        The propagated distribution is generally non-Gaussian. No joint
        state transition or cross-time intervention effect is implied.
        """
        if not isfinite(target_time) or target_time < self.decision_time:
            raise ValueError("Target time must be finite and no earlier than decision time")
        if isinstance(intervention_nodes, (str, bytes)):
            raise TypeError("Intervention nodes must be an ordered sequence")
        nodes = tuple(intervention_nodes)
        if not nodes or len(set(nodes)) != len(nodes):
            raise ValueError("Intervention nodes must be nonempty and distinct")
        if outcome not in self.graph.nodes or any(node not in self.graph.nodes for node in nodes):
            raise ValueError("Interventions and outcome must belong to the original graph")
        if X.ndim < 2 or X.shape[-1] != len(nodes):
            raise ValueError("Candidate columns must align with intervention nodes")
        context = self.validate_context(context, nodes, outcome)
        fixed = X.new_tensor(list(context.values())).expand(*X.shape[:-1], len(context))
        full = torch.cat((X.new_full((*X.shape[:-1], 1), target_time), X, fixed), dim=-1)
        return self.model.sample_interventions(
            full,
            intervention_nodes=(self.time_node, *nodes, *context),
            outcome=outcome,
            sample_shape=sample_shape,
            observation_noise=observation_noise,
        )


    def validate_context(
        self,
        context: Mapping[str, float] | None,
        intervention_nodes: Sequence[str],
        outcome: str,
    ) -> dict[str, float]:
        """Validate fixed original roots under causal sufficiency.

        Fixing an original root at a given time is equivalent to conditioning
        on that root under the independent exogenous noise assumption.
        Endogenous evidence requires a separate inference procedure.
        """
        fixed = dict(context or {})
        for node, value in fixed.items():
            if (
                node not in self.graph.nodes
                or self.graph.parents_of(node)
                or node in intervention_nodes
                or node == outcome
            ):
                raise ValueError("Context must be a non-action, non-outcome original root")
            if not isfinite(value):
                raise ValueError("Context values must be finite")
        return fixed

    def sample_masked_interventions(
        self,
        X: Tensor,
        mask: Tensor,
        *,
        intervention_nodes: Sequence[str],
        outcome: str,
        target_time: float,
        sample_shape: torch.Size | None = None,
        observation_noise: bool = False,
        context: Mapping[str, float] | None = None,
    ) -> Tensor:
        """Propagate joint samples with different hard interventions per row.

        X has shape [..., q, d], mask is boolean [q, d] in the same node
        order. Inactive values are ignored. Each mechanism draws a joint
        GP sample over candidate rows before replacing intervened entries.
        The resulting batch shares epistemic mechanism uncertainty.
        """
        mechanisms = self.mechanisms
        if not isfinite(target_time) or target_time < self.decision_time:
            raise ValueError("Target time must be finite and no earlier than decision time")
        if isinstance(intervention_nodes, (str, bytes)):
            raise TypeError("Intervention nodes must be an ordered sequence")
        nodes = tuple(intervention_nodes)
        if (
            not nodes
            or len(set(nodes)) != len(nodes)
            or not set(nodes).issubset(self.graph.nodes)
            or outcome not in self.graph.nodes
        ):
            raise ValueError("Intervention nodes and outcome must belong to the original graph")
        if (
            X.ndim < 2
            or X.shape[-2] < 1
            or X.shape[-1] != len(nodes)
            or X.dtype != self.dtype
            or X.device != self.device
            or mask.shape != X.shape[-2:]
            or mask.dtype != torch.bool
            or mask.device != X.device
            or not mask.any(-1).all()
        ):
            raise ValueError("Invalid candidate or intervention mask")
        if not torch.isfinite(X[..., mask]).all():
            raise ValueError("Active intervention values must be finite")
        fixed = self.validate_context(context, nodes, outcome)
        shape = torch.Size([128]) if sample_shape is None else torch.Size(sample_shape)
        if not shape or any(n < 1 for n in shape):
            raise ValueError("Sample shape must have positive dimensions")
        prefix = shape + X.shape[:-1]
        time = X.new_full(prefix, target_time)
        values: dict[str, Tensor] = {}
        columns = {node: index for index, node in enumerate(nodes)}
        required = {outcome}
        for node in reversed(self.graph.topological_order):
            if node not in required or node in fixed:
                continue
            column = columns.get(node)
            if column is None or not mask[:, column].all():
                required.update(self.graph.parents_of(node))
        for node in self.graph.topological_order:
            if node not in required:
                continue
            if node in fixed:
                values[node] = X.new_full(prefix, fixed[node])
                continue
            column = columns.get(node)
            if column is not None and mask[:, column].all():
                values[node] = X[..., column].expand(prefix)
                continue
            inputs = torch.stack(
                [time, *(values[parent] for parent in self.graph.parents_of(node))], dim=-1
            )
            posterior = mechanisms[node].posterior(inputs, observation_noise=observation_noise)
            sample = posterior.rsample(sample_shape=torch.Size()).squeeze(-1)
            if column is not None:
                sample = torch.where(mask[:, column], X[..., column].expand(prefix), sample)
            if not torch.isfinite(sample).all():
                raise ValueError(f"Non-finite propagated values for node {node!r}")
            values[node] = sample
        return values[outcome]
