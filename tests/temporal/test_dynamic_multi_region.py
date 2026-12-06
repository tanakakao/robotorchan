"""Arrival and generation contracts for dynamic multi-region TuRBO."""

import pytest
import torch

from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.trust_region.dynamic_multi import DynamicMultiRegionState
from robotorchan.optim.trust_region.dynamic_multi_search import propose_dynamic_multi_region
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


@pytest.mark.parametrize("maximize", [True, False])
def test_multi_region_mixed_joint_draw_and_fixed_geometry(maximize):
    x = torch.tensor(
        [[0, 0.1, 0, 0, 0], [0.1, 0.8, 1, 2, 1], [0.2, 0.4, 2, 0, 0]],
        dtype=torch.double,
    )
    y = x[:, 1:2] + 0.1 * x[:, 2:3]
    bounds = x.new_tensor([[0, 0, 0, 0, 0], [1, 1, 2, 2, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(2,), categorical_values={3: (0, 2)})
    model = make_dynamic_gp(x, y, decision_time=0.4, cat_dims=[3]).eval()
    state = DynamicMultiRegionState(
        regions=(TuRBOState(dim=1, batch_size=1), TuRBOState(dim=1, batch_size=2)),
        restart_lengths=(0.8, 0.8),
    )
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1]), x.new_tensor([1]), 0.1),)
    )
    kwargs = dict(
        decision_time=0.4,
        target_time=0.6,
        context_indices=(4,),
        context=x.new_tensor([1]),
        variable_space=space,
        constraints=constraints,
        num_candidates=16,
        seed=23,
        maximize=maximize,
    )
    first = propose_dynamic_multi_region(model, state, bounds, **kwargs)
    repeat = propose_dynamic_multi_region(model, state, bounds, **kwargs)
    assert first.region_index == repeat.region_index
    torch.testing.assert_close(first.candidates, repeat.candidates)
    torch.testing.assert_close(first.sampled_score, repeat.sampled_score)
    assert first.centers.shape == (2, 5)
    assert torch.unique(first.centers, dim=0).shape[0] == 2
    points = first.candidates
    assert len(points) == state.regions[first.region_index].batch_size
    assert torch.all(points[:, 0] == 0.6)
    assert torch.all(points[:, 4] == 1)
    assert torch.all(points[:, 1] >= 0.1)
    assert torch.all(points[:, 2] == points[:, 2].round())
    assert torch.all((points[:, 3] == 0) | (points[:, 3] == 2))
    held = [0, 2, 3, 4]
    torch.testing.assert_close(first.local_bounds[:, :, held], bounds[:, held].expand(2, -1, -1))
    local = first.local_bounds[first.region_index]
    assert ((points >= local[0]) & (points <= local[1])).all()
    torch.testing.assert_close(
        x.new_tensor(first.reference_value),
        model.posterior(first.centers[first.region_index : first.region_index + 1])
        .mean.detach()
        .reshape(()),
    )
    second = propose_dynamic_multi_region(
        model,
        state,
        bounds,
        previous_centers=first.centers,
        previous_generations=(0, 0),
        excluded_X=points,
        **kwargs,
    )
    assert not (second.candidates[:, None] == points[None]).all(-1).any()
