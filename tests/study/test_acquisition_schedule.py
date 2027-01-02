"""Acquisition scheduling through the Study inspection and proposal builder."""

import pytest
import torch

from robotorchan.study import AcquisitionSchedule, AcquisitionStage, create_study


def _acquisition(model, beta=1.0):
    return model, beta


def test_schedule_thresholds_and_replacement():
    schedule = AcquisitionSchedule(
        (
            AcquisitionStage(2, _acquisition, {"beta": 4.0}),
            AcquisitionStage(5, _acquisition, {"beta": 0.5}),
        )
    )
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        acquisition=_acquisition,
        acquisition_kwargs={"beta": 8.0},
        acquisition_schedule=schedule,
    )
    model = object()
    for n, expected in [(1, 8.0), (2, 4.0), (4, 4.0), (5, 0.5)]:
        x = torch.zeros(n, 1)
        assert study._generator.build_acquisition(model, x, x) == (model, expected)


def test_schedule_validation():
    stage = AcquisitionStage(2, _acquisition)
    with pytest.raises(ValueError, match="strictly increasing"):
        AcquisitionSchedule((stage, stage))
    with pytest.raises(ValueError, match="nonnegative"):
        AcquisitionStage(-1, _acquisition)
    with pytest.raises(ValueError, match="stages"):
        AcquisitionSchedule(())
