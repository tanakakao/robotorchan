"""Deadline-aware information value of independently arriving observations."""

import math
from collections.abc import Callable, Sequence

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.sampling.list_sampler import ListSampler
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor

from robotorchan.acquisition.decoupled import (
    qDecoupledActiveLearning,
    qDecoupledExpectedPredictiveInformationGain,
    qDecoupledKnowledgeGradient,
    qDecoupledParticleKnowledgeGradient,
)
from robotorchan.acquisition.temporal.classification import TemporalClassificationInformationGain
from robotorchan.acquisition.temporal.information import TemporalConditionalInformationGain
from robotorchan.models.heterogeneous import HeterogeneousModel
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory


class _TemporalMaskedAcquisition(AcquisitionFunction):
    """Shared arrival-clock contract for temporal masked utilities."""

    requires_derivative_free = True

    def __init__(
        self,
        acquisition: AcquisitionFunction,
        history: TemporalEvaluationHistory,
        *,
        decision_time: float,
        deadline: float,
        arrival: Callable[[Tensor], Tensor],
    ) -> None:
        super().__init__(model=acquisition.model)
        if (
            not math.isfinite(decision_time)
            or not math.isfinite(deadline)
            or deadline < decision_time
            or history.Y.shape[1] != self.model.num_outputs
        ):
            raise ValueError("Invalid decision clock, deadline or history")
        self.arrival = arrival
        self.decision_time = decision_time
        self.deadline = deadline
        self.time_dim = history.time_dim
        self.register_buffer("X_evaluation_mask", acquisition.X_evaluation_mask.clone())
        pending_mask = (
            history.mask
            & ~history.resolved(decision_time)
            & (history.start_times <= decision_time)[:, None]
            & (history.arrival_times <= deadline)
        )
        pending_X, pending_mask = history.expanded_inputs(pending_mask)
        self.register_buffer("pending_inputs", pending_X.clone())
        self.register_buffer("pending_mask", pending_mask.clone())
        self.X_pending = None

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None:
            raise NotImplementedError("Pending evaluations require the temporal history")
        super().set_X_pending(None)

    def timely_mask(self, X: Tensor) -> Tensor:
        """Return the paid output mask intersected with the deadline."""
        mask = self.X_evaluation_mask
        if (
            mask.shape != (X.shape[-2], self.model.num_outputs)
            or mask.dtype != torch.bool
            or mask.device != X.device
            or not mask.any(-1).all()
        ):
            raise ValueError("Invalid candidate evaluation mask")
        arrivals = self.arrival(X)
        if (
            arrivals.shape != (*X.shape[:-1], self.model.num_outputs)
            or arrivals.dtype != X.dtype
            or arrivals.device != X.device
            or not torch.isfinite(arrivals).all()
            or (arrivals < X[..., self.time_dim, None]).any()
            or (X[..., self.time_dim] < self.decision_time).any()
        ):
            raise ValueError("Invalid candidate arrival clocks")
        return mask & (arrivals <= self.deadline)


class TemporalDecoupledInformationGain(_TemporalMaskedAcquisition):
    """Conditional predictive information available by a terminal deadline.

    Candidate arrival callbacks return absolute clocks with shape [..., q, m].
    Late outputs contribute no information but remain part of the paid mask.
    Pending arrival times must be known scheduling estimates, not hidden labels.
    Each output contributes its own conditional EPIG under independent GPs.
    """

    def __init__(
        self,
        information: qDecoupledExpectedPredictiveInformationGain,
        history: TemporalEvaluationHistory,
        *,
        decision_time: float,
        deadline: float,
        arrival: Callable[[Tensor], Tensor],
    ) -> None:
        super().__init__(
            information, history, decision_time=decision_time, deadline=deadline, arrival=arrival
        )
        self.information = information

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        timely = self.timely_mask(X).reshape(-1, *self.X_evaluation_mask.shape)
        flat = X.reshape(-1, X.shape[-2], X.shape[-1])
        results = []
        for candidate, available in zip(flat, timely, strict=True):
            result = candidate.sum() * 0
            for j, component in enumerate(self.information.components):
                if not available[:, j].any():
                    continue
                selected = candidate[available[:, j]].unsqueeze(0)
                pending = self.pending_inputs[self.pending_mask[:, j]].to(X).unsqueeze(0)
                if pending.shape[-2]:
                    joint = torch.cat((pending, selected), dim=-2)
                    gain = component(joint) - component(pending)
                else:
                    gain = component(selected)
                result = result + self.information.output_weights[j] * gain.reshape(())
            results.append(result)
        return torch.stack(results).reshape(X.shape[:-2])


class TemporalDecoupledKnowledgeGradient(_TemporalMaskedAcquisition):
    """Incremental finite-set KG relative to timely pending observations.

    Independent fantasy integrations estimate the joint and pending-only
    terminal utilities. Finite-sample differences may be negative. The
    deadline is deterministic; use derivative-free search.
    """

    def __init__(
        self,
        knowledge_gradient: qDecoupledKnowledgeGradient,
        history: TemporalEvaluationHistory,
        *,
        decision_time: float,
        deadline: float,
        arrival: Callable[[Tensor], Tensor],
        pending_sampler: ListSampler,
    ) -> None:
        super().__init__(
            knowledge_gradient,
            history,
            decision_time=decision_time,
            deadline=deadline,
            arrival=arrival,
        )
        self.knowledge_gradient = knowledge_gradient
        if (
            not isinstance(pending_sampler, ListSampler)
            or len(pending_sampler.samplers) != self.model.num_outputs
            or pending_sampler.sample_shape != knowledge_gradient.sampler.sample_shape
        ):
            raise ValueError("Pending sampler must match the KG fantasy dimensions")
        if len(self.pending_inputs):
            baseline = qDecoupledKnowledgeGradient(
                self.model,
                knowledge_gradient.decision_X,
                knowledge_gradient.weights,
                pending_sampler,
                self.pending_mask,
                constraint_indices=knowledge_gradient.constraint_indices,
                constraint_thresholds=knowledge_gradient.constraint_thresholds,
                infeasible_utility=knowledge_gradient.infeasible_utility,
            )
            with torch.no_grad():
                value = baseline.expected_terminal_value(
                    self.pending_inputs.unsqueeze(0), self.pending_mask
                ).reshape(())
        else:
            value = knowledge_gradient.current_value
        self.register_buffer("pending_value", value.detach().clone())

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        timely = self.timely_mask(X).reshape(-1, *self.X_evaluation_mask.shape)
        flat = X.reshape(-1, X.shape[-2], X.shape[-1])
        results = []
        for candidate, available in zip(flat, timely, strict=True):
            rows = available.any(-1)
            if not rows.any():
                results.append(candidate.sum() * 0)
                continue
            joint = torch.cat((self.pending_inputs.to(X), candidate[rows]), dim=0)
            mask = torch.cat((self.pending_mask, available[rows]), dim=0)
            value = self.knowledge_gradient.expected_terminal_value(joint.unsqueeze(0), mask)
            results.append(value.reshape(()) - self.pending_value)
        return torch.stack(results).reshape(X.shape[:-2])


class TemporalHeterogeneousInformationGain(_TemporalMaskedAcquisition):
    """Weighted conditional information for independent heterogeneous outputs.

    Gaussian outputs target a latent reference vector; categorical outputs
    target marginal future labels. Weights express a common utility scale.
    Classification uses joint probability samples for pending conditioning.
    """

    def __init__(
        self,
        model: HeterogeneousModel,
        history: TemporalEvaluationHistory,
        reference_X: Tensor,
        X_evaluation_mask: Tensor,
        output_weights: Tensor,
        observation_variances: Sequence[float | None],
        *,
        decision_time: float,
        deadline: float,
        arrival: Callable[[Tensor], Tensor],
        num_samples: int = 128,
    ) -> None:
        if len(observation_variances) != model.num_outputs:
            raise ValueError("Provide one observation variance per output")
        components = []
        for child, noise in zip(model.entries, observation_variances, strict=True):
            categorical = callable(getattr(child, "probability_posterior", None))
            if categorical:
                if noise is not None:
                    raise ValueError("Categorical outputs require observation variance=None")
                component = TemporalClassificationInformationGain(
                    child, reference_X, num_samples=num_samples
                )
            else:
                if noise is None:
                    raise ValueError("Regression outputs require observation variance")
                component = TemporalConditionalInformationGain(
                    child, reference_X, observation_variance=noise
                )
            components.append(component)
        base = qDecoupledActiveLearning(model, components, X_evaluation_mask, output_weights)
        super().__init__(
            base, history, decision_time=decision_time, deadline=deadline, arrival=arrival
        )
        self.information = base
        for j, component in enumerate(base.components):
            pending = self.pending_inputs[self.pending_mask[:, j]]
            component.set_X_pending(pending if len(pending) else None)

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        timely = self.timely_mask(X).reshape(-1, *self.X_evaluation_mask.shape)
        flat = X.reshape(-1, X.shape[-2], X.shape[-1])
        results = []
        for candidate, available in zip(flat, timely, strict=True):
            result = candidate.sum() * 0
            for j, component in enumerate(self.information.components):
                if available[:, j].any():
                    selected = candidate[available[:, j]].unsqueeze(0)
                    gain = component(selected).reshape(())
                    result = result + self.information.output_weights[j] * gain
            results.append(result)
        return torch.stack(results).reshape(X.shape[:-2])


class TemporalDecoupledParticleKnowledgeGradient(_TemporalMaskedAcquisition):
    """Deadline-aware heterogeneous KG using shared conditional particles.

    Only observations scheduled to arrive by the deadline contribute to the
    terminal utility. Pending outcomes are integrated, never read from history.
    The paid evaluation mask is preserved for cost accounting. Finite particle
    estimates can be negative and require derivative-free candidate search.
    """

    def __init__(
        self,
        knowledge_gradient: qDecoupledParticleKnowledgeGradient,
        history: TemporalEvaluationHistory,
        *,
        decision_time: float,
        deadline: float,
        arrival: Callable[[Tensor], Tensor],
    ) -> None:
        super().__init__(
            knowledge_gradient,
            history,
            decision_time=decision_time,
            deadline=deadline,
            arrival=arrival,
        )
        self.knowledge_gradient = knowledge_gradient

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        timely = self.timely_mask(X).reshape(-1, *self.X_evaluation_mask.shape)
        flat = X.reshape(-1, X.shape[-2], X.shape[-1])
        results = []
        for candidate, available in zip(flat, timely, strict=True):
            rows = available.any(-1)
            if not rows.any():
                results.append(candidate.sum() * 0)
                continue
            joint = torch.cat((self.pending_inputs.to(X), candidate[rows]), dim=0)
            mask = torch.cat((self.pending_mask, available[rows]), dim=0)
            value = self.knowledge_gradient.incremental_value(
                joint.unsqueeze(0), mask, n_pending=len(self.pending_inputs)
            )
            results.append(value.reshape(()))
        return torch.stack(results).reshape(X.shape[:-2])
