"""Sequential arrival and retention contracts for dynamic multi-region BO."""

import pytest
import torch

from robotorchan.optim.trust_region.dynamic_multi import DynamicMultiRegionState
from robotorchan.optim.trust_region.dynamic_multi_loop import run_dynamic_multi_region
from robotorchan.optim.trust_region.turbo import TuRBOState
from robotorchan.temporal.drift import RetrainingPolicy


@pytest.mark.parametrize("half_life", [None, 0.2])
def test_multi_region_loop_delayed_history(half_life):
    x = torch.tensor([[0, 0.1], [0.1, 0.8], [0.2, 0.4]], dtype=torch.double)
    y = -(x[:, 1:] - 0.5).square()
    bounds = x.new_tensor([[0, 0], [1, 1]])
    state = DynamicMultiRegionState(
        regions=(TuRBOState(dim=1), TuRBOState(dim=1)),
        restart_lengths=(0.8, 0.8),
    )
    decisions = x.new_tensor([0.3, 0.4, 0.7, 0.8])
    targets = x.new_tensor([0.4, 0.5, 0.75, 0.9])
    arrivals = x.new_tensor([0.85, 0.6, 0.79, 1.0])

    def evaluate(z):
        return -(z[:, 1:] - z[:, :1]).square()

    result = run_dynamic_multi_region(
        x,
        y,
        bounds,
        decisions,
        targets,
        evaluate,
        state=state,
        available_times=arrivals,
        initial_available_times=x.new_tensor([0, 0.1, 0.65]),
        max_count=4,
        half_life=half_life,
        fit_steps=2,
        num_candidates=8,
        seed=11,
    )
    assert result.training_counts.tolist() == [2, 2, 4, 4]
    assert result.region_lengths.shape == (4, 2)
    assert result.region_centers.shape == (4, 2, 2)
    assert result.region_generations.shape == (4, 2)
    assert result.final_state.completed == ("1", "2")
    assert tuple(key for key, _ in result.final_state.pending) == ("0", "3")
    for i, points in enumerate(result.candidates):
        assert len(points) == 1
        torch.testing.assert_close(points[:, 0], targets[i : i + 1])
        torch.testing.assert_close(result.outcomes[i], evaluate(points))
        assert int(result.region_indices[i]) in (0, 1)
    assert state.clock is None
    assert not state.pending


def test_unarrived_initial_labels_do_not_affect_proposal():
    x = torch.tensor([[0, 0.2], [0.1, 0.8], [0.2, 0.4]], dtype=torch.double)
    y = x[:, 1:].clone()
    changed = y.clone()
    changed[-1] = 10000
    state = DynamicMultiRegionState(
        regions=(TuRBOState(dim=1), TuRBOState(dim=1)),
        restart_lengths=(0.8, 0.8),
    )

    def evaluate(z):
        return z[:, 1:]

    kwargs = dict(
        bounds=x.new_tensor([[0, 0], [1, 1]]),
        decision_times=x.new_tensor([0.3]),
        target_times=x.new_tensor([0.4]),
        evaluate=evaluate,
        state=state,
        initial_available_times=x.new_tensor([0, 0.1, 0.9]),
        fit_steps=2,
        num_candidates=8,
        seed=17,
    )
    first = run_dynamic_multi_region(x, y, **kwargs)
    second = run_dynamic_multi_region(x, changed, **kwargs)
    torch.testing.assert_close(first.candidates[0], second.candidates[0])
    torch.testing.assert_close(first.region_centers, second.region_centers)
    torch.testing.assert_close(first.reference_values, second.reference_values)
    assert first.training_counts.tolist() == [2]
    assert first.final_state == second.final_state


@pytest.mark.parametrize("restart_on_drift", [False, True])
def test_region_drift_only_after_arrival(restart_on_drift):
    x = torch.tensor([[0, 0.2], [0.1, 0.8], [0.2, 0.4]], dtype=torch.double)
    y = x[:, 1:].clone()
    state = DynamicMultiRegionState(
        regions=(
            TuRBOState(dim=1, success_tolerance=10),
            TuRBOState(dim=1, success_tolerance=10),
        ),
        restart_lengths=(0.8, 0.8),
    )

    def evaluate(z):
        return z.new_full((len(z), 1), 100.0)

    result = run_dynamic_multi_region(
        x,
        y,
        x.new_tensor([[0, 0], [1, 1]]),
        x.new_tensor([0.3, 0.4, 0.7]),
        x.new_tensor([0.35, 0.5, 0.8]),
        evaluate,
        state=state,
        available_times=x.new_tensor([0.6, 0.9, 1.0]),
        drift_policy=RetrainingPolicy(warning_threshold=1, retrain_threshold=2),
        drift_window_size=2,
        restart_on_drift=restart_on_drift,
        fit_steps=2,
        num_candidates=8,
        seed=17,
    )
    region = int(result.region_indices[0])
    assert result.retention_actions == ("update", "update", "window_refit")
    assert result.training_counts.tolist() == [3, 3, 2]
    assert result.drift_scores[:2].eq(0).all()
    assert result.drift_scores[2, region] >= 2
    assert result.drift_scores[2, 1 - region] == 0
    assert result.region_generations[2, region] == int(restart_on_drift)
    assert result.region_generations[2, 1 - region] == 0
    assert result.final_state.completed == ("0",)
