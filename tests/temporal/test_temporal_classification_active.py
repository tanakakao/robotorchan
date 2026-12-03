import pytest
import torch

from robotorchan.acquisition.temporal_classification import (
    TemporalClassificationInformationGain,
    make_temporal_classification_acquisition,
)
from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.optim.dynamic import optimize_acqf_at_time


@pytest.mark.parametrize(
    "cls,classes",
    [
        (BinarySingleTaskGPClassifier, 2),
        (MulticlassSingleTaskGPClassifier, 3),
        (OrdinalSingleTaskGPClassifier, 3),
    ],
)
@pytest.mark.parametrize("q", [1, 2])
def test_temporal_classification_candidates(cls, classes, q):
    t = torch.linspace(0, 0.4, 9, dtype=torch.double)
    X = torch.stack((t, torch.linspace(0, 1, len(t), dtype=t.dtype)), -1)
    Y = (torch.arange(len(t), device=X.device) % classes)[:, None]
    if classes == 2:
        Y = Y.to(X)
    kwargs = {"num_classes": classes} if classes > 2 else {}
    model = cls(X, Y, inducing_points=X[::2].clone(), **kwargs)
    model.fit(epochs=2)
    model.eval()
    methods = ["entropy", "margin", "bald", "probability_variance"]
    if classes == 2:
        methods.append("straddle")
    for method in methods:
        acq = make_temporal_classification_acquisition(model, method=method, q=q, num_samples=8)
        candidate, value = optimize_acqf_at_time(
            acq,
            X.new_tensor([[0, 0], [1, 1]]),
            decision_time=0.4,
            target_time=0.6,
            q=q,
            optimizer="sobol",
            raw_samples=8,
            seed=7,
        )
        assert candidate.shape == (q, 2)
        torch.testing.assert_close(candidate[:, 0], X.new_full((q,), 0.6))
        assert torch.isfinite(value).all()
    future = X[-3:].clone()
    future[:, 0] = 0.9
    information = TemporalClassificationInformationGain(model, future, num_samples=16)
    candidate, value = optimize_acqf_at_time(
        information,
        X.new_tensor([[0, 0], [1, 1]]),
        decision_time=0.4,
        target_time=0.6,
        q=q,
        optimizer="sobol",
        raw_samples=8,
        seed=7,
    )
    torch.testing.assert_close(candidate[:, 0], X.new_full((q,), 0.6))
    assert torch.isfinite(value).all()
    assert (value >= 0).all()
    information.set_X_pending(X[-1:])
    pending_candidate, pending_value = optimize_acqf_at_time(
        information,
        X.new_tensor([[0, 0], [1, 1]]),
        decision_time=0.4,
        target_time=0.6,
        q=q,
        optimizer="sobol",
        raw_samples=8,
        seed=7,
    )
    assert pending_candidate.shape == (q, 2)
    assert torch.isfinite(pending_value).all()
    assert (pending_value >= 0).all()
    information.set_X_pending(X)
    with pytest.raises(ValueError, match="256"):
        information(candidate)
    information.set_X_pending(None)
    if classes > 2:
        with pytest.raises(ValueError, match="binary"):
            make_temporal_classification_acquisition(model, method="straddle", q=q)
    with pytest.raises(ValueError, match="positive integer"):
        make_temporal_classification_acquisition(model, q=0)
    with pytest.raises(ValueError, match="256"):
        make_temporal_classification_acquisition(model, q=9)
