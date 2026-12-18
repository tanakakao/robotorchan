"""Regression-protection tests for classification metadata additions."""

from robotorchan.acquisition.capabilities import AcquisitionPurpose, PosteriorRequirement
from robotorchan.acquisition.compatibility import (
    CompatibilityStatus,
    check_model_acquisition_compatibility,
)
from robotorchan.acquisition.registry import ACQUISITION_REGISTRY
from robotorchan.models.capabilities import ModelCapabilities, ObservationType
from robotorchan.models.classification import CLASSIFICATION_MODEL_REGISTRY
from robotorchan.models.registry import MODEL_REGISTRY


def test_model_capabilities_default_to_regression_observations() -> None:
    capabilities = ModelCapabilities()

    assert capabilities.observation_type is ObservationType.REGRESSION


def test_every_regression_registry_entry_remains_regression() -> None:
    assert MODEL_REGISTRY
    assert all(
        entry.capabilities.observation_type is ObservationType.REGRESSION
        for entry in MODEL_REGISTRY.values()
    )


def test_classification_registry_remains_separate_from_regression_registry() -> None:
    assert CLASSIFICATION_MODEL_REGISTRY
    assert set(MODEL_REGISTRY).isdisjoint(CLASSIFICATION_MODEL_REGISTRY)


def test_existing_active_learning_acquisitions_remain_regression_compatible() -> None:
    regression_active_learning = (
        name
        for name, entry in ACQUISITION_REGISTRY.items()
        if entry.capabilities.purpose is AcquisitionPurpose.ACTIVE_LEARNING
        and ObservationType.REGRESSION in entry.capabilities.observation_types
        and not entry.capabilities.requires_preference
        and not entry.capabilities.requires_heterogeneous_model
        and entry.capabilities.posterior_requirement
        is not PosteriorRequirement.EXTERNAL_PARAMETER_POSTERIOR
        and name != "TemporalDecoupledInformationGain"
    )

    for acquisition_name in regression_active_learning:
        result = check_model_acquisition_compatibility("SingleTaskGP", acquisition_name)
        assert result.status is CompatibilityStatus.COMPATIBLE, acquisition_name


def test_existing_botorch_bo_acquisition_remains_regression_compatible() -> None:
    result = check_model_acquisition_compatibility(
        "SingleTaskGP",
        "qLogExpectedImprovement",
    )

    assert result.status is CompatibilityStatus.COMPATIBLE
    assert result.reasons == ()


def test_regression_acquisitions_do_not_silently_become_classification_only() -> None:
    for name, entry in ACQUISITION_REGISTRY.items():
        if name in {
            "BALD",
            "LatentStraddle",
            "MarginUncertainty",
            "PredictiveEntropy",
            "ProbabilityVariance",
            "TemporalClassificationInformationGain",
            "qBALD",
            "qLatentStraddle",
            "qMarginUncertainty",
            "qPredictiveEntropy",
            "qProbabilityVariance",
        }:
            continue
        assert ObservationType.REGRESSION in entry.capabilities.observation_types, name


def test_preference_acquisitions_require_preference_models() -> None:
    names = {
        name
        for name, entry in ACQUISITION_REGISTRY.items()
        if entry.capabilities.requires_preference
    }
    assert names == {
        "AnalyticExpectedUtilityOfBestOption",
        "qExpectedUtilityOfBestOption",
        "PairwiseBayesianActiveLearningByDisagreement",
    }
    for name in names:
        result = check_model_acquisition_compatibility("SingleTaskGP", name)
        assert result.status is CompatibilityStatus.INCOMPATIBLE
        assert "acquisition requires preference model support" in result.reasons
        result = check_model_acquisition_compatibility("PairwiseGP", name)
        assert result.status is CompatibilityStatus.COMPATIBLE, (name, result.reasons)


def test_external_parameter_design_does_not_imply_gp_compatibility() -> None:
    names = {
        name
        for name, entry in ACQUISITION_REGISTRY.items()
        if entry.capabilities.posterior_requirement
        is PosteriorRequirement.EXTERNAL_PARAMETER_POSTERIOR
    }
    assert "qGaussianParameterInformationGain" in names
    for name in names:
        for model in ("SingleTaskGP", "MixedSingleTaskGP", "binary.standard"):
            result = check_model_acquisition_compatibility(model, name)
            assert result.status is CompatibilityStatus.INCOMPATIBLE, (model, name)
