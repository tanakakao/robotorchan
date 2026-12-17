import pytest
import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.temporal_feasibility import TemporalLogFeasibility
from robotorchan.acquisition.temporal_robust import TemporalRobustAcquisition
from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.classification.multiclass.standard.single_task import (
    MulticlassSingleTaskGPClassifier,
)
from robotorchan.models.classification.ordinal.standard.single_task import (
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.objectives.risk import Expectation, WorstCase
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.safety.temporal import optimize_temporal_safe_acqf
from robotorchan.semantics.constraints import ContinuousConstraint
from robotorchan.semantics.safety_bounds import safety_confidence_bounds


def data():
    t = torch.linspace(0, 0.4, 9, dtype=torch.double)
    x = torch.stack((t, torch.linspace(0, 1, len(t), dtype=t.dtype)), -1)
    return x, x.new_tensor([[0, 0], [1, 1]])


@pytest.mark.parametrize(
    "cls,classes",
    [
        (BinarySingleTaskGPClassifier, 2),
        (MulticlassSingleTaskGPClassifier, 3),
        (OrdinalSingleTaskGPClassifier, 3),
    ],
)
@pytest.mark.parametrize("q", [1, 2])
def test_classification_log_feasibility(cls, classes, q):
    X, bounds = data()
    Y = (torch.arange(len(X)) % classes)[:, None]
    if classes == 2:
        Y = Y.to(X)
    kwargs = {"num_classes": classes} if classes > 2 else {}
    classifier = cls(X, Y, inducing_points=X[::2].clone(), **kwargs)
    classifier.fit(epochs=2)
    classifier.eval()
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    base = make_dynamic_acquisition(
        model,
        method="ei",
        best_f=0.5,
        q=q,
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=2),
    )
    feasible = (1,) if classes == 2 else (1, 2)
    acq = TemporalLogFeasibility(base, classifier, feasible_classes=feasible)
    batch = X[:q].clone().unsqueeze(0)
    batch[..., 0] = 0.6
    probabilities = classifier.probability_posterior(batch).mean
    assert probabilities.shape == (1, q, classes)
    expected = probabilities[..., list(feasible)].sum(-1).log().sum(-1)
    torch.testing.assert_close(acq(batch), acq(batch))
    torch.testing.assert_close(acq(batch), base(batch) + expected)
    candidate, value = optimize_acqf_at_time(
        acq,
        bounds,
        decision_time=0.4,
        target_time=0.6,
        q=q,
        optimizer="sobol",
        raw_samples=8,
        seed=2,
    )
    torch.testing.assert_close(candidate[:, 0], X.new_full((q,), 0.6))
    assert torch.isfinite(value).all()
    with pytest.raises(ValueError, match="Pending"):
        acq.set_X_pending(X[:1])


@pytest.mark.parametrize("q", [1, 2])
def test_temporal_safety(q):
    X, bounds = data()
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    safety = make_dynamic_gp(
        X,
        X.new_full((len(X), 1), -2),
        decision_time=0.4,
        train_Yvar=X.new_full((len(X), 1), 0.001),
    ).eval()
    acq = make_dynamic_acquisition(model, q=q)
    constraints = [ContinuousConstraint(output=0, threshold=10.0)]
    candidate, _ = optimize_temporal_safe_acqf(
        acq,
        safety,
        bounds,
        constraints,
        decision_time=0.4,
        target_time=0.6,
        q=q,
        raw_samples=8,
        seed=2,
    )
    torch.testing.assert_close(candidate[:, 0], X.new_full((q,), 0.6))
    _, safe = safety_confidence_bounds(safety, candidate, constraints)
    assert safe.all()
    with pytest.raises(ValueError, match="no feasible"):
        optimize_temporal_safe_acqf(
            acq,
            safety,
            bounds,
            [ContinuousConstraint(output=0, threshold=-100.0)],
            decision_time=0.4,
            target_time=0.6,
            q=q,
            raw_samples=8,
        )


@pytest.mark.parametrize("risk", [Expectation(), WorstCase()])
def test_robust_utility(risk):
    X, _ = data()
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    base = make_dynamic_acquisition(model)
    offsets = X.new_tensor([[-0.1], [0.1]])
    robust = TemporalRobustAcquisition(base, offsets, dimensions=(1,), risk=risk)
    query = X.new_tensor([[[0.6, 0.5]], [[0.6, 0.7]]]).requires_grad_()
    shift = X.new_tensor([0, 0.1])
    expected = risk(torch.stack((base(query - shift), base(query + shift)), -1))
    torch.testing.assert_close(robust(query), expected)
    assert torch.isfinite(torch.autograd.grad(robust(query).sum(), query)[0]).all()
    with pytest.raises(ValueError, match="non-time"):
        TemporalRobustAcquisition(base, offsets, dimensions=(0,))
