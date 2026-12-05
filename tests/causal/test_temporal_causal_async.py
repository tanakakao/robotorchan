"""Check pending causal gain and asynchronous budget settlement."""

import pytest
import torch

from robotorchan.causal.data import CausalObservation
from robotorchan.causal.graph import CausalGraph
from robotorchan.causal.intervention import HardIntervention
from robotorchan.causal.temporal import TemporalCausalObservation, TemporalGPStructuralCausalModel
from robotorchan.causal.temporal_proposal import TemporalCausalLogEI
from robotorchan.causal.temporal_workflow import TemporalCausalSession
from robotorchan.temporal.cost import TemporalScenarioCost
from robotorchan.workflow.cost_budget import CostBudget


def history():
    return [
        TemporalCausalObservation(
            CausalObservation({"x": i / 5, "y": i / 5 + i / 10}),
            i / 10,
            i / 10 if i < 4 else 0.85,
        )
        for i in range(5)
    ]


@pytest.mark.parametrize("maximize", [True, False])
def test_pending_incremental_gain(maximize):
    graph = CausalGraph({"x": (), "y": ("x",)})
    model = TemporalGPStructuralCausalModel(graph, history(), decision_time=0.5)
    model.fit(optimizer_kwargs={"options": {"maxiter": 2}})
    X = torch.tensor([[0.4], [0.8]], dtype=torch.double)
    P = torch.tensor([[0.2]], dtype=torch.double)
    joint = torch.cat((P, X))
    best_f = 0.5
    acq = TemporalCausalLogEI(
        model,
        intervention_nodes=("x",),
        outcome="y",
        target_time=0.6,
        best_f=best_f,
        maximize=maximize,
        mc_samples=16,
        seed=9,
        pending_interventions=[HardIntervention({"x": 0.2})],
    )
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        samples = model.sample_masked_interventions(
            joint,
            torch.ones_like(joint, dtype=torch.bool),
            intervention_nodes=("x",),
            outcome="y",
            target_time=0.6,
            sample_shape=torch.Size([16]),
        )
        gains = (samples - best_f if maximize else best_f - samples).clamp_min(0)
        expected = (gains.amax(-1) - gains[:, 0]).mean()
        torch.testing.assert_close(acq(X), expected.clamp_min(torch.finfo(X.dtype).tiny).log())


def test_async_session_reservations_and_arrival_order():
    graph = CausalGraph({"x": (), "y": ("x",)})
    budget = CostBudget(9.0)
    session = TemporalCausalSession(graph, "y", history(), budget=budget)
    groups = [("x",)]
    bounds = {"x": (0.0, 1.0)}

    def scenarios(X, mask):
        base = torch.ones_like(X[..., :1])
        return torch.stack((base, 2 * base))

    options = dict(
        target_time=0.7,
        best_f=0.1,
        q=2,
        raw_samples=4,
        mc_samples=8,
        fit_options={"options": {"maxiter": 2}},
        scenario_cost=TemporalScenarioCost(scenarios),
    )
    first = session.ask(groups, bounds, decision_time=0.5, **options)
    second = session.ask(groups, bounds, decision_time=0.6, **options)
    assert first.pending and second.pending
    assert first.proposal.total_cost == pytest.approx(3.0)
    assert first.proposal.reservation_cost == pytest.approx(4.0)
    assert budget.reserved == pytest.approx(8.0)
    assert budget.remaining == pytest.approx(1.0)
    assert len(session.arrived(0.6)) == 4
    with pytest.raises(ValueError, match="No affordable"):
        session.ask(groups, bounds, decision_time=0.6, **options)
    assert len(session.batches) == 2
    with pytest.raises(ValueError, match="Measurements"):
        session.tell(second.number, [{"y": 0.5}], arrival_time=0.8, actual_cost=2.0)
    assert budget.reserved == pytest.approx(8.0)
    assert session.batches[1].pending
    completed = session.tell(
        second.number, [{"y": 0.5}, {"y": 0.7}], arrival_time=0.8, actual_cost=2.0
    )
    assert not completed.pending and not completed.failed
    assert len(session.arrived(0.8)) == 6
    assert budget.spent == pytest.approx(2.0)
    assert budget.reserved == pytest.approx(4.0)
    assert budget.remaining == pytest.approx(3.0)
    failed = session.tell(first.number, None, arrival_time=0.9, actual_cost=5.0)
    assert failed.failed and not failed.pending
    assert len(session.arrived(0.9)) == 7
    assert budget.spent == pytest.approx(7.0)
    assert budget.reserved == 0.0
    assert budget.remaining == pytest.approx(2.0)
    with pytest.raises(ValueError, match="already settled"):
        session.tell(first.number, None, arrival_time=0.9, actual_cost=1.0)
    with pytest.raises(ValueError, match="nondecreasing"):
        session.arrived(0.8)
    assert budget.spent == pytest.approx(7.0)
