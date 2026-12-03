"""Log-space improvement weighting for time-dependent classification constraints."""

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor, nn

from robotorchan.semantics.probability import ClassificationProbabilityOfFeasibility


class TemporalLogFeasibility(AcquisitionFunction):
    """Add log marginal feasibility to a log improvement acquisition.

    Product reduction assumes independent feasibility events across q.
    Minimum reduction is a heuristic, not a joint probability. Pending
    candidates require separate joint modeling and are not supported.
    """

    def __init__(
        self,
        log_acquisition: AcquisitionFunction,
        classifier: nn.Module,
        *,
        feasible_classes: tuple[int, ...] = (1,),
        q_reduction: str = "product",
    ) -> None:
        super().__init__(model=log_acquisition.model)
        if q_reduction not in {"product", "minimum"}:
            raise ValueError("Unknown q reduction")
        pending = getattr(log_acquisition, "X_pending", None)
        if pending is not None and pending.numel():
            raise ValueError("Pending candidates are not supported")
        self.log_acquisition = log_acquisition
        self.feasibility = ClassificationProbabilityOfFeasibility(
            classifier, feasible_classes=feasible_classes
        )
        self.q_reduction = q_reduction
        self.X_pending = None

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None and X_pending.numel():
            raise ValueError("Pending candidates are not supported")
        super().set_X_pending(X_pending)

    def forward(self, X: Tensor) -> Tensor:
        # The public probability posterior preserves q and uses seeded QMC
        # for multiclass moments, unlike stochastic legacy predict_proba.
        classifier = self.feasibility.model
        if callable(getattr(classifier, "probability_posterior", None)):
            probabilities = classifier.probability_posterior(X).mean
            probability = probabilities[..., list(self.feasibility.feasible_classes)].sum(-1)
        else:
            probability = self.feasibility(X)
        if X.shape[-2] == 1 and probability.shape == X.shape[:-2]:
            probability = probability.unsqueeze(-1)
        if probability.shape != X.shape[:-1]:
            raise ValueError("Expected one feasibility probability per candidate")
        if not torch.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("Invalid feasibility probabilities")
        log_p = probability.clamp_min(torch.finfo(probability.dtype).tiny).log()
        reduction = log_p.sum(-1) if self.q_reduction == "product" else log_p.amin(-1)
        value = self.log_acquisition(X) + reduction
        return value.masked_fill((probability == 0).any(-1), -torch.inf)
