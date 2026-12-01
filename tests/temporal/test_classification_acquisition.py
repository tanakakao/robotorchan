import pytest
import torch
from botorch.acquisition.monte_carlo import qExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition.active_learning.classification import qBALD, qPredictiveEntropy
from robotorchan.acquisition.classification_constraints import FeasibilityWeightedAcquisition
from robotorchan.models.classification import (
    BinarySingleTaskGPClassifier,
    MixedBinarySingleTaskGPClassifier,
    MixedMulticlassSingleTaskGPClassifier,
    MixedOrdinalSingleTaskGPClassifier,
    MulticlassSingleTaskGPClassifier,
    OrdinalSingleTaskGPClassifier,
)
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.optim.backends.sampling import optimize_acqf_sampling
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.semantics.probability import ClassificationProbabilityOfFeasibility
from robotorchan.temporal import classification_forecast


@pytest.mark.parametrize("kind", ["binary", "multiclass", "ordinal"])
@pytest.mark.parametrize("mixed", [False, True])
def test_future_classification_bo_al(kind, mixed):
    torch.manual_seed(31)
    t = torch.linspace(0, 0.7, 12, dtype=torch.double)
    x = torch.stack((t, torch.rand_like(t)), -1)
    if mixed:
        x = torch.cat((x, (torch.arange(len(x)) % 2).to(x)[:, None]), -1)
    c = 2 if kind == "binary" else 3
    y = torch.arange(len(x)) % c
    families = {
        "binary": (BinarySingleTaskGPClassifier, MixedBinarySingleTaskGPClassifier),
        "multiclass": (MulticlassSingleTaskGPClassifier, MixedMulticlassSingleTaskGPClassifier),
        "ordinal": (OrdinalSingleTaskGPClassifier, MixedOrdinalSingleTaskGPClassifier),
    }
    kwargs = {"num_classes": c} if c > 2 else {}
    if mixed:
        kwargs.update(cat_dims=[2])
    classifier = families[kind][int(mixed)](x, y, inducing_points=x[::3].clone(), **kwargs)
    classifier.fit(epochs=2)
    classifier.eval()
    objective_y = (x[:, :1] + x[:, 1:2]).sin()
    regression = SingleTaskGP(x, objective_y).eval()
    acquisition = qExpectedImprovement(
        regression, best_f=objective_y.max(), sampler=SobolQMCNormalSampler(torch.Size([16]))
    )
    feasible_classes = tuple(range(1, c))
    pof = ClassificationProbabilityOfFeasibility(classifier, feasible_classes=feasible_classes)
    constrained = FeasibilityWeightedAcquisition(acquisition, pof)
    # Optimize future times only. Fidelity, time scheduling and causal intervention
    # policies are outside this compatibility test.
    bounds = x.new_tensor(
        [[0.75, 0.0, 0.0], [1.0, 1.0, 1.0]] if mixed else [[0.75, 0.0], [1.0, 1.0]]
    )
    space = MixedVariableSpace(bounds, categorical_values={2: (0.0, 1.0)}) if mixed else None
    for acq in (
        qPredictiveEntropy(classifier),
        qBALD(classifier, num_samples=16),
        constrained,
    ):
        candidate, value = optimize_acqf_sampling(
            acq,
            bounds,
            q=2,
            num_samples=16,
            method="sobol",
            seed=7,
            variable_space=space,
        )
        assert candidate.shape == (2, x.shape[-1])
        assert torch.isfinite(value).all()
        assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()
        if mixed:
            assert (candidate[:, 2] == candidate[:, 2].round()).all()
        forecast = classification_forecast(classifier, candidate)
        assert forecast.probabilities.shape == (2, c)
        assert torch.isfinite(forecast.probabilities).all()
