"""Classification active learning on explicit temporal input coordinates."""

from typing import Literal

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor

from robotorchan.acquisition.active_learning.classification import (
    BALD,
    LatentStraddle,
    MarginUncertainty,
    PredictiveEntropy,
    ProbabilityVariance,
    qBALD,
    qLatentStraddle,
    qMarginUncertainty,
    qPredictiveEntropy,
    qProbabilityVariance,
)


def make_temporal_classification_acquisition(
    model: Model,
    *,
    method: Literal["entropy", "margin", "bald", "probability_variance", "straddle"] = "bald",
    q: int = 1,
    num_samples: int = 128,
    beta: float = 1.96,
) -> AcquisitionFunction:
    """Reuse native classification acquisitions on a time-aware classifier.

    Time is an ordinary model input, fixed by optimize_acqf_at_time.
    Batch BALD accounts for joint labels; other batch scores are marginal
    averages. Straddle is binary only. The model must already be fitted
    on observations available at the decision clock.
    """
    if type(q) is not int or q < 1:
        raise ValueError("q must be a positive integer")
    classes = getattr(model, "num_classes", None)
    if not isinstance(classes, int) or classes < 2:
        raise ValueError("Expected a classifier with at least two classes")
    if method == "entropy":
        return (PredictiveEntropy if q == 1 else qPredictiveEntropy)(model)
    if method == "margin":
        return (MarginUncertainty if q == 1 else qMarginUncertainty)(model)
    if method == "probability_variance":
        return (ProbabilityVariance if q == 1 else qProbabilityVariance)(
            model, num_samples=num_samples
        )
    if method == "bald":
        if q > 1 and classes**q > 256:
            raise ValueError("Joint BALD requires num_classes**q <= 256")
        return (BALD if q == 1 else qBALD)(model, num_samples=num_samples)
    if method == "straddle":
        return (LatentStraddle if q == 1 else qLatentStraddle)(model, beta=beta)
    raise ValueError("Unknown temporal classification acquisition")


class TemporalClassificationInformationGain(AcquisitionFunction):
    """Mean predictive label MI between a candidate batch and future reference rows.

    Joint probability samples must preserve dependence across all input rows.
    Conditional labels are independent given the sampled probabilities.
    Reference labels are evaluated marginally, not as one joint label vector.
    Pending labels are marginalized using the same joint probability samples.
    """

    def __init__(
        self,
        model: Model,
        reference_X: Tensor,
        *,
        num_samples: int = 128,
        weights: Tensor | None = None,
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(model=model)
        classes = getattr(model, "num_classes", 0)
        if (
            not isinstance(classes, int)
            or classes < 2
            or not callable(getattr(model, "sample_class_probabilities", None))
            or num_samples < 2
            or reference_X.ndim != 2
            or not len(reference_X)
            or not reference_X.is_floating_point()
            or not torch.isfinite(reference_X).all()
        ):
            raise ValueError("Expected a classifier, finite reference and at least two samples")
        if weights is None:
            weights = reference_X.new_ones(len(reference_X))
        if (
            weights.shape != (len(reference_X),)
            or weights.dtype != reference_X.dtype
            or weights.device != reference_X.device
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("Invalid reference weights")
        weights = weights / weights.max()
        self.register_buffer("reference_X", reference_X.detach().clone())
        self.register_buffer("weights", (weights / weights.sum()).detach().clone())
        self.num_samples = num_samples
        self.num_classes = classes
        self.register_buffer("X_pending", None)
        self.set_X_pending(X_pending)

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None:
            if (
                X_pending.ndim != 2
                or X_pending.shape[-1] != self.reference_X.shape[-1]
                or not torch.isfinite(X_pending).all()
            ):
                raise ValueError("Expected finite pending rows aligned with reference")
            X_pending = X_pending.detach().clone()
        self.X_pending = X_pending

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        n_pending = 0 if self.X_pending is None else len(self.X_pending)
        if n_pending:
            pending = self.X_pending.to(X).expand(*X.shape[:-2], -1, -1)
            X = torch.cat((pending, X), dim=-2)
        q = X.shape[-2]
        c = self.num_classes
        if c**q > 256 or X.shape[-1] != self.reference_X.shape[-1]:
            raise ValueError("Expected matching input dimensions and num_classes**(q + pending) <= 256")
        reference = self.reference_X.to(X).expand(*X.shape[:-2], -1, -1)
        samples = self.model.sample_class_probabilities(
            torch.cat((X, reference), dim=-2), sample_shape=torch.Size([self.num_samples])
        )
        if samples.shape != (self.num_samples, *X.shape[:-2], q + len(self.reference_X), c):
            raise ValueError("Probability samples must preserve joint input and class dimensions")
        candidate = samples[..., :q, :]
        target = samples[..., q:, :]
        class_indices = torch.arange(c, device=X.device)
        labels = torch.cartesian_prod(*[class_indices for _ in range(q)]).reshape(-1, q)
        index = labels.reshape(*((1,) * (candidate.ndim - 2)), -1, q, 1)
        selected = (
            candidate.unsqueeze(-3)
            .expand(*candidate.shape[:-2], len(labels), q, c)
            .gather(-1, index.expand(*candidate.shape[:-2], len(labels), q, 1))
            .squeeze(-1)
        )
        batch_prob = selected.prod(dim=-1)
        joint = torch.einsum("s...l,s...rc->...lrc", batch_prob, target) / self.num_samples
        marginal = self._label_information(joint)
        if n_pending:
            grouped = joint.unflatten(-3, (c**n_pending, c ** (q - n_pending)))
            marginal = marginal - self._label_information(grouped.sum(dim=-3))
        marginal = marginal.clamp_min(0)
        return (marginal * self.weights.to(X)).sum(-1)

    @staticmethod
    def _label_information(joint: Tensor) -> Tensor:
        independent = joint.sum(-1, keepdim=True) * joint.sum(-3, keepdim=True)
        tiny = torch.finfo(joint.dtype).tiny
        information = joint * (joint.clamp_min(tiny).log() - independent.clamp_min(tiny).log())
        return information.sum(dim=(-3, -1))
