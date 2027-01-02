"""Adaptive acquisition selection and fixed-schedule fallback."""

import torch

from robotorchan.study import (
    AcquisitionSchedule,
    AcquisitionStage,
    AdaptiveAcquisitionRule,
    AdaptiveAcquisitionSchedule,
    StagnationCondition,
    create_study,
)


def _acquisition(model, beta=1.0):
    return beta


def test_adaptive_override():
    fixed = AcquisitionSchedule((AcquisitionStage(0, _acquisition, {"beta": 0.5}),))
    adaptive = AdaptiveAcquisitionSchedule(
        (AdaptiveAcquisitionRule(StagnationCondition(2), AcquisitionStage(0, _acquisition)),)
    )
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        acquisition_schedule=fixed,
        adaptive_schedule=adaptive,
    )
    x = torch.zeros(3, 1)
    assert study._generator.build_acquisition(None, x, torch.tensor([[1.0], [1.0], [1.0]])) == 1.0
    assert study._generator.build_acquisition(None, x, torch.tensor([[1.0], [2.0], [3.0]])) == 0.5


def test_rule_priority_and_q():
    first = AcquisitionStage(0, _acquisition)
    second = AcquisitionStage(0, _acquisition, {"beta": 2.0})
    schedule = AdaptiveAcquisitionSchedule(
        (
            AdaptiveAcquisitionRule(lambda m, x, y, q: q == 2, first),
            AdaptiveAcquisitionRule(lambda m, x, y, q: True, second),
        )
    )
    x = torch.zeros(3, 1)
    assert schedule.resolve(None, x, x, q=2) is first
    assert schedule.resolve(None, x, x, q=1) is second
