"""Arrival and generation contracts for dynamic multi-region TuRBO."""

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.knowledge_gradient import qKnowledgeGradient
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.temporal.cost import TemporalCostAwareAcquisition
from robotorchan.acquisition.temporal.information import TemporalConditionalVarianceReduction
from robotorchan.acquisition.temporal.robust import TemporalRobustAcquisition
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim import create_model_proposal
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.trust_region.dynamic_multi import DynamicMultiRegionState
from robotorchan.optim.trust_region.dynamic_multi_loop import run_dynamic_multi_region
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
    repeat = create_model_proposal("propose_dynamic_multi_region", **kwargs)(model, state, bounds)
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


def test_multi_region_forecast_joint_search_and_all_scenario_constraints():
    x = torch.tensor(
        [[0, 0.2, 0], [0.1, 0.8, 1], [0.2, 0.4, 0], [0.3, 0.9, 1]],
        dtype=torch.double,
    )
    y = x[:, 1:2] - x[:, 2:3]
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    model = make_dynamic_gp(x, y, decision_time=0.4).eval()
    state = DynamicMultiRegionState(
        regions=(TuRBOState(dim=1), TuRBOState(dim=1)),
        restart_lengths=(0.8, 0.8),
    )
    scenarios = x.new_tensor([[0], [1]])
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1, 2]), x.new_tensor([1, -0.4]), 0.1),)
    )
    kwargs = dict(
        decision_time=0.4,
        target_time=0.6,
        context_indices=(2,),
        context=scenarios[0],
        forecast_scenarios=scenarios,
        forecast_weights=x.new_tensor([1, 3]),
        constraints=constraints,
        num_candidates=16,
        seed=42,
    )
    proposal = propose_dynamic_multi_region(model, state, bounds, **kwargs)
    repeat = propose_dynamic_multi_region(model, state, bounds, **kwargs)
    torch.testing.assert_close(proposal.candidates, repeat.candidates)
    torch.testing.assert_close(proposal.sampled_score, repeat.sampled_score)
    assert torch.all(proposal.candidates[:, 1] >= 0.5)
    assert torch.all(proposal.centers[:, 1] >= 0.5)
    assert torch.all(proposal.candidates[:, 2] == 0)
    center = proposal.centers[proposal.region_index : proposal.region_index + 1].clone()
    with torch.no_grad():
        first = model.posterior(center).mean.reshape(())
        center[:, 2] = 1
        second = model.posterior(center).mean.reshape(())
    torch.testing.assert_close(x.new_tensor(proposal.reference_value), (first + 3 * second) / 4)
    kwargs["forecast_weights"] = x.new_tensor([1, 0])
    zero = propose_dynamic_multi_region(model, state, bounds, **kwargs)
    assert torch.all(zero.candidates[:, 1] >= 0.5)


def test_multi_region_forecast_realized_context_does_not_leak_into_selection():
    x = torch.tensor(
        [[0, 0.2, 0], [0.1, 0.8, 1], [0.2, 0.4, 0], [0.3, 0.9, 1]],
        dtype=torch.double,
    )
    y = x[:, 1:2] - x[:, 2:3]
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    state = DynamicMultiRegionState(
        regions=(TuRBOState(dim=1), TuRBOState(dim=1)),
        restart_lengths=(0.8, 0.8),
    )

    def evaluate(points):
        return points[:, 1:2] - points[:, 2:3]

    kwargs = dict(
        state=state,
        available_times=x.new_tensor([0.9, 1.0]),
        context_indices=(2,),
        forecast_scenarios=x.new_tensor([[[0], [1]], [[0], [1]]]),
        forecast_weights=x.new_tensor([[1, 2], [2, 1]]),
        fit_steps=2,
        num_candidates=8,
        seed=7,
    )
    decisions = x.new_tensor([0.4, 0.5])
    targets = x.new_tensor([0.6, 0.7])
    first = run_dynamic_multi_region(
        x, y, bounds, decisions, targets, evaluate, contexts=x.new_zeros((2, 1)), **kwargs
    )
    second = run_dynamic_multi_region(
        x, y, bounds, decisions, targets, evaluate, contexts=x.new_ones((2, 1)), **kwargs
    )
    torch.testing.assert_close(first.region_indices, second.region_indices)
    torch.testing.assert_close(first.region_centers, second.region_centers)
    torch.testing.assert_close(first.training_counts, second.training_counts)
    assert first.training_counts.tolist() == [4, 4]
    for a, b in zip(first.candidates, second.candidates, strict=True):
        torch.testing.assert_close(a[:, :2], b[:, :2])
        assert torch.all(a[:, 2] == 0)
        assert torch.all(b[:, 2] == 1)
    assert len(first.final_state.pending) == 2
    assert len(second.final_state.pending) == 2


def test_multi_region_joint_acquisition_factory():
    x = torch.tensor([[0, 0.2], [0.1, 0.8], [0.2, 0.4]], dtype=torch.double)
    bounds = x.new_tensor([[0, 0], [1, 1]])
    model = make_dynamic_gp(x, x[:, 1:2], decision_time=0.4).eval()
    state = DynamicMultiRegionState(
        regions=(TuRBOState(dim=1, batch_size=2), TuRBOState(dim=1, batch_size=2)),
        restart_lengths=(0.8, 0.8),
    )
    evaluated = []

    class Utility(AcquisitionFunction):
        def forward(self, X):
            assert X.shape[-2:] == (2, 2)
            assert torch.all(X[..., 0] == 0.6)
            assert torch.all(X[:, 0, 1] != X[:, 1, 1])
            evaluated.append(X.clone())
            return (X[:, 0, 1] - X[:, 1, 1]).abs()

    proposal = propose_dynamic_multi_region(
        model,
        state,
        bounds,
        decision_time=0.4,
        target_time=0.6,
        acquisition_factory=lambda i, q: Utility(model),
        num_candidates=16,
        seed=23,
    )
    assert len(evaluated) == 2
    scores = torch.cat([(b[:, 0, 1] - b[:, 1, 1]).abs() for b in evaluated])
    torch.testing.assert_close(proposal.sampled_score, scores.max())
    assert proposal.candidates.shape == (2, 2)


def test_multi_region_conditional_variance_reduction():
    x = torch.tensor([[0, 0.2], [0.1, 0.8], [0.2, 0.4]], dtype=torch.double)
    bounds = x.new_tensor([[0, 0], [1, 1]])
    model = make_dynamic_gp(x, x[:, 1:2], decision_time=0.4).eval()
    state = DynamicMultiRegionState(
        regions=(TuRBOState(dim=1, batch_size=2), TuRBOState(dim=1, batch_size=2)),
        restart_lengths=(0.8, 0.8),
    )
    reference = x.new_tensor([[0.9, 0.2], [0.9, 0.8]])
    pending = x.new_tensor([[0.5, 0.4]])
    acq = TemporalConditionalVarianceReduction(
        model, reference, observation_variance=0.05, X_pending=pending
    )
    proposal = propose_dynamic_multi_region(
        model,
        state,
        bounds,
        decision_time=0.4,
        target_time=0.6,
        acquisition_factory=lambda i, q: acq,
        excluded_X=pending,
        num_candidates=8,
        seed=19,
    )
    torch.testing.assert_close(
        proposal.sampled_score, acq(proposal.candidates.unsqueeze(0)).reshape(())
    )
    assert torch.isfinite(proposal.sampled_score)
    assert proposal.sampled_score >= 0


@pytest.mark.parametrize("q", [1, 2])
def test_multi_region_robust_cost_aware_logei(q):
    x = torch.tensor([[0, 0.2], [0.1, 0.8], [0.2, 0.4]], dtype=torch.double)
    bounds = x.new_tensor([[0, 0], [1, 1]])
    model = make_dynamic_gp(x, x[:, 1:2], decision_time=0.4).eval()
    state = DynamicMultiRegionState(
        regions=(TuRBOState(dim=1, batch_size=q), TuRBOState(dim=1, batch_size=q)),
        restart_lengths=(0.8, 0.8),
    )
    reference = x.new_tensor([[0.6, 0.2], [0.6, 0.8]])
    constraints = CandidateConstraints(
        inequality_constraints=(
            (torch.tensor([1]), x.new_tensor([1]), 0.1),
            (torch.tensor([1]), x.new_tensor([-1]), -0.9),
        )
    )
    base = make_dynamic_acquisition(
        model,
        method="ei",
        q=q,
        reference_X=reference,
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=7),
    )
    robust = TemporalRobustAcquisition(
        base, x.new_tensor([[-0.05], [0.05]]), dimensions=(1,), log_worst_case=True
    )
    acquisition = TemporalCostAwareAcquisition(
        robust, cost=lambda points: 1 + points[..., 1], log_utility=True
    )
    proposal = propose_dynamic_multi_region(
        model,
        state,
        bounds,
        decision_time=0.4,
        target_time=0.6,
        constraints=constraints,
        acquisition_factory=lambda i, size: acquisition,
        num_candidates=8,
        seed=17,
    )
    points = proposal.candidates
    assert points.shape == (q, 2)
    assert torch.all(points[:, 0] == 0.6)
    assert torch.all((points[:, 1] >= 0.1) & (points[:, 1] <= 0.9))
    torch.testing.assert_close(proposal.sampled_score, acquisition(points.unsqueeze(0)).reshape(()))


def test_multi_region_rejects_one_shot_acquisition():
    x = torch.tensor([[0, 0.2], [0.1, 0.8], [0.2, 0.4]], dtype=torch.double)
    bounds = x.new_tensor([[0, 0], [1, 1]])
    model = make_dynamic_gp(x, x[:, 1:2], decision_time=0.4).eval()
    state = DynamicMultiRegionState(
        regions=(TuRBOState(dim=1),),
        restart_lengths=(0.8,),
    )
    acquisition = qKnowledgeGradient(model, num_fantasies=4)
    with pytest.raises(NotImplementedError, match="one-shot"):
        propose_dynamic_multi_region(
            model,
            state,
            bounds,
            decision_time=0.4,
            target_time=0.6,
            acquisition_factory=lambda i, q: acquisition,
            num_candidates=8,
        )


@pytest.mark.parametrize("n_regions", [1, 2])
def test_factory_proposal_reservation_and_generation(n_regions):
    x = torch.tensor([[0, 0.2], [0.1, 0.8], [0.2, 0.4]], dtype=torch.double)
    model = make_dynamic_gp(x, x[:, 1:2], decision_time=0.4).eval()
    bounds = x.new_tensor([[0, 0], [1, 1]])
    state = DynamicMultiRegionState(
        regions=tuple(TuRBOState(dim=1, batch_size=2) for _ in range(n_regions)),
        restart_lengths=(0.8,) * n_regions,
    )
    kwargs = dict(decision_time=0.4, target_time=0.6, seed=42, num_candidates=16)
    propose = create_model_proposal("propose_dynamic_multi_region", **kwargs)
    direct = propose_dynamic_multi_region(model, state, bounds, **kwargs)
    result = propose(model, state, bounds)
    assert result.region_index == direct.region_index
    assert result.reference_value == direct.reference_value
    for field in ("candidates", "centers", "local_bounds", "sampled_score"):
        torch.testing.assert_close(getattr(result, field), getattr(direct, field))
    assert not state.pending
    reserved = state.reserve(
        "batch",
        region_index=result.region_index,
        decision_time=0.4,
        evaluation_time=0.6,
        reference_value=result.reference_value,
    )
    with pytest.raises(ValueError, match="Arrival must follow"):
        reserved.complete("batch", x.new_ones(2), arrival_time=0.5)
    restarted = reserved.restart_region(result.region_index)
    completed = restarted.complete("batch", x.new_ones(2), arrival_time=0.8)
    assert completed.regions == restarted.regions
    assert completed.completed == ("batch",)
    assert not completed.pending
    assert completed.clock == 0.8
    assert not state.pending
