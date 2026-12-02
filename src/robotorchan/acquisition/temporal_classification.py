"""Classification active learning on explicit temporal input coordinates."""

from typing import Literal

from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model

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
