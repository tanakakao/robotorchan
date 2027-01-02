"""Model and optimizer schedule selection."""

import pytest

from robotorchan.study import (
    ModelSchedule,
    ModelStage,
    OptimizerSchedule,
    OptimizerStage,
    create_study,
)


def _model(x, y, **kwargs):
    return None


def test_component_schedule():
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        model_schedule=ModelSchedule((ModelStage(3, _model, {"tag": 1}),)),
        optimizer_schedule=OptimizerSchedule((OptimizerStage(3, "botorch", {"num_restarts": 2}),)),
    )
    generator = study._generator
    assert generator.resolve_model(2)[0] is not _model
    assert generator.resolve_model(3) == (_model, {"tag": 1})
    assert generator.resolve_optimizer(2) == ("botorch", {})
    assert generator.resolve_optimizer(3) == ("botorch", {"num_restarts": 2})


def test_invalid_schedule():
    stage = ModelStage(1, _model)
    with pytest.raises(ValueError, match="strictly increasing"):
        ModelSchedule((stage, stage))
    with pytest.raises(ValueError, match="dispatcher"):
        OptimizerStage(0, "not-a-backend")
