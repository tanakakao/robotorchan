"""Public schedule shorthand and backward compatibility."""

import pytest

from robotorchan.study import (
    AcquisitionStage,
    AdaptiveAcquisitionRule,
    ModelStage,
    OptimizerStage,
    StagnationCondition,
    create_study,
)


def _constructor(*args, **kwargs):
    return None


def test_schedule_sequences():
    rule = AdaptiveAcquisitionRule(
        StagnationCondition(2), acquisition=_constructor, acquisition_kwargs={"beta": 4.0}
    )
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        acquisition_schedule=[AcquisitionStage(0, _constructor)],
        model_schedule=[ModelStage(0, _constructor)],
        optimizer_schedule=[OptimizerStage(0, "botorch")],
        adaptive_schedule=[rule],
    )
    generator = study._generator
    assert generator.acquisition_schedule.resolve(0).acquisition is _constructor
    assert generator.resolve_model(0)[0] is _constructor
    assert generator.resolve_optimizer(0)[0] == "botorch"
    assert generator.adaptive_schedule.rules == (rule,)
    assert rule.stage.start_trial == 0
    assert rule.stage.kwargs == {"beta": 4.0}


def test_rule_legacy_and_conflicting_arguments():
    condition = StagnationCondition(2)
    stage = AcquisitionStage(3, _constructor)
    assert AdaptiveAcquisitionRule(condition, stage).stage is stage
    with pytest.raises(ValueError, match="not both"):
        AdaptiveAcquisitionRule(condition, stage, acquisition=_constructor)
    with pytest.raises(ValueError, match="required"):
        AdaptiveAcquisitionRule(condition)
