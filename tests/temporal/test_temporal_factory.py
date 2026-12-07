"""Standard factory discovery of temporal acquisition constructors."""

import pytest
import torch

from robotorchan.acquisition.factory import (
    create_acquisition,
    get_acquisition_class,
    list_acquisitions,
)
from robotorchan.acquisition.temporal_active import (
    TemporalConditionalInformationGain,
    TemporalConditionalVarianceReduction,
)
from robotorchan.models.temporal.dynamic import make_dynamic_gp


@pytest.mark.parametrize(
    "name",
    [
        "ForecastAwareAcquisition",
        "TemporalIntegratedVarianceReduction",
        "TemporalInformationGain",
        "TemporalUncertainty",
        "TemporalLevelSetReduction",
        "TemporalConditionalVarianceReduction",
        "TemporalConditionalInformationGain",
        "TemporalConditionalLevelSetReduction",
        "TemporalClassificationInformationGain",
        "TemporalCostAwareAcquisition",
        "TemporalDecoupledInformationGain",
        "TemporalDecoupledKnowledgeGradient",
        "TemporalHeterogeneousInformationGain",
        "TemporalDecoupledParticleKnowledgeGradient",
        "TemporalRobustAcquisition",
        "TemporalBinaryRobustAcquisition",
        "TemporalCategoricalRobustAcquisition",
    ],
)
def test_temporal_acquisition_discovery(name):
    assert name in list_acquisitions()
    assert get_acquisition_class(name).__name__ == name
    assert "_TemporalMaskedAcquisition" not in list_acquisitions()


@pytest.mark.parametrize(
    "constructor", [TemporalConditionalVarianceReduction, TemporalConditionalInformationGain]
)
def test_temporal_factory_preserves_conditional_information(constructor):
    X = torch.tensor([[0.0, 0.2], [0.1, 0.5], [0.3, 0.8]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.8, 0.2], [0.9, 0.7]])
    pending = X.new_tensor([[0.5, 0.4]])
    kwargs = dict(observation_variance=0.01, X_pending=pending)
    direct = constructor(model, reference, **kwargs)
    factory = create_acquisition(constructor.__name__, model, reference, **kwargs)
    assert type(factory) is constructor
    assert factory.model is model
    for q in (1, 2):
        points = X.new_tensor([[0.6, 0.3], [0.6, 0.8]])[:q]
        torch.testing.assert_close(factory(points), direct(points))
