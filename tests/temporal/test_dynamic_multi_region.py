"""Arrival and generation contracts for dynamic multi-region TuRBO."""

import pytest
import torch

from robotorchan.optim.trust_region.dynamic_multi import DynamicMultiRegionState
from robotorchan.optim.trust_region.turbo import TuRBOState


def make_state():
    return DynamicMultiRegionState(
        regions=(
            TuRBOState(
                dim=2,
                batch_size=1,
                length=0.4,
                length_min=0.15,
                failure_tolerance=1,
                success_tolerance=1,
            ),
            TuRBOState(dim=2, batch_size=2, length=0.8, success_tolerance=1),
        ),
        restart_lengths=(0.4, 0.8),
    )


def test_region_local_arrival_and_stale_generation():
    state = make_state()
    state = state.reserve(
        "slow", region_index=0, decision_time=0.1, evaluation_time=0.2, reference_value=5
    )
    state = state.reserve(
        "fast", region_index=0, decision_time=0.2, evaluation_time=0.3, reference_value=5
    )
    state = state.reserve(
        "other", region_index=1, decision_time=0.2, evaluation_time=0.3, reference_value=10
    )
    second = state.regions[1]
    state = state.complete("fast", torch.tensor([0.0]), arrival_time=0.4)
    assert state.regions[0].length == 0.2
    assert state.regions[1] == second
    state = state.reserve(
        "restart", region_index=0, decision_time=0.4, evaluation_time=0.5, reference_value=5
    )
    state = state.complete("restart", torch.tensor([0.0]), arrival_time=0.6)
    assert state.regions[0].restart_count == 1
    assert state.regions[0].length == 0.4
    fresh = state.regions[0]
    state = state.complete("slow", torch.tensor([1000.0]), arrival_time=0.7)
    assert state.regions[0] == fresh
    state = state.complete("other", torch.tensor([[11.0], [12.0]]), arrival_time=0.8)
    assert state.regions[0] == fresh
    assert state.regions[1].length == 1.6
    assert not state.pending
    assert state.completed == ("fast", "restart", "slow", "other")


def test_region_reservation_validation_and_minimization():
    state = make_state().reserve(
        "a", region_index=0, decision_time=0.2, evaluation_time=0.4, reference_value=2
    )
    with pytest.raises(ValueError, match="already been used"):
        state.reserve(
            "a", region_index=1, decision_time=0.2, evaluation_time=0.4, reference_value=2
        )
    with pytest.raises(ValueError, match="Arrival must follow"):
        state.complete("a", torch.tensor([1.0]), arrival_time=0.3)
    with pytest.raises(ValueError, match="finite scalar outcomes"):
        state.complete("a", torch.tensor([1.0, 2.0]), arrival_time=0.5)
    with pytest.raises(ValueError, match="Invalid proposal clocks"):
        state.reserve(
            "b", region_index=0, decision_time=0.1, evaluation_time=0.5, reference_value=2
        )
    updated = state.complete("a", torch.tensor([1.0]), arrival_time=0.5, maximize=False)
    assert updated.regions[0].length == 0.8
    assert updated.regions[1] == state.regions[1]
    assert state.regions[0].length == 0.4
    with pytest.raises(ValueError, match="already completed"):
        updated.complete("a", torch.tensor([1.0]), arrival_time=0.6)
    with pytest.raises(ValueError, match="already been used"):
        updated.reserve(
            "a", region_index=0, decision_time=0.6, evaluation_time=0.7, reference_value=2
        )
