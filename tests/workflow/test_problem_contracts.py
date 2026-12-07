"""Tests for purpose-specific ProblemSpec contracts."""

import pytest

from robotorchan.workflow.problem import ProblemPurpose, ProblemSpec
from robotorchan.workflow.recommendation import recommend_compatible_workflows


def test_problem_spec_rejects_non_positive_q() -> None:
    with pytest.raises(ValueError, match="q must be at least 1"):
        ProblemSpec(purpose=ProblemPurpose.BAYESIAN_OPTIMIZATION, q=0)


def test_active_learning_rejects_bo_constraint_semantics() -> None:
    with pytest.raises(
        ValueError,
        match="constrained is only defined for Bayesian optimization",
    ):
        ProblemSpec(purpose=ProblemPurpose.ACTIVE_LEARNING, constrained=True)


def test_q_greater_than_one_includes_only_batch_capable_active_learning() -> None:
    spec = ProblemSpec(
        purpose=ProblemPurpose.ACTIVE_LEARNING,
        q=2,
    )

    recommendations = recommend_compatible_workflows(spec)
    assert recommendations
    assert {item.acquisition_name for item in recommendations} == {
        "qBoundaryVariance",
        "qConditionalExpectedPredictiveInformationGain",
        "qDecoupledExpectedPredictiveInformationGain",
        "qExpectedPredictiveInformationGain",
        "qJointExpectedPredictiveInformationGain",
        "qJointPosteriorEntropy",
        "qPosteriorStd",
        "qPosteriorVariance",
        "qRandomizedStraddle",
        "qStraddle",
    }


@pytest.mark.parametrize("purpose", ["bayesian_optimization", "active_learning"])
def test_static_workflow_excludes_temporal_components(purpose) -> None:
    from robotorchan.acquisition.registry import TEMPORAL_ACQUISITIONS
    from robotorchan.optim.factory import list_temporal_optimizers
    from robotorchan.workflow import SelectionStatus, evaluate_components, recommend

    spec = ProblemSpec(purpose=purpose)
    inventory = evaluate_components(spec)
    for item in inventory.acquisitions:
        if item.name in TEMPORAL_ACQUISITIONS:
            assert item.status is SelectionStatus.INCOMPATIBLE
    for item in inventory.optimizers:
        if item.name in list_temporal_optimizers():
            assert item.status is SelectionStatus.INCOMPATIBLE
    assert all(
        item.acquisition_name not in TEMPORAL_ACQUISITIONS
        for item in recommend(spec, model="SingleTaskGP", acquisition="auto")
    )


def test_temporal_al_reuses_standard_model_and_time_optimizer() -> None:
    from robotorchan.workflow import SelectionStatus, check_compatibility, recommend

    spec = ProblemSpec(purpose="active_learning", temporal=True, q=2)
    name = "TemporalInformationGain"
    result = check_compatibility(
        spec, model="SingleTaskGP", acquisition=name, optimizer="optimize_acqf_at_time"
    )
    assert result.status is SelectionStatus.CONDITIONAL, result.reasons
    recommendations = recommend(spec, model="SingleTaskGP", acquisition=name)
    assert len(recommendations) == 1
    assert recommendations[0].optimizer_name == "optimize_acqf_at_time"
    assert name in {item.acquisition_name for item in recommend_compatible_workflows(spec)}
