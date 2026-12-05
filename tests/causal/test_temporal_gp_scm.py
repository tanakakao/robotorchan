import math

import pytest
import torch

from robotorchan.causal.data import CausalObservation
from robotorchan.causal.graph import CausalGraph
from robotorchan.causal.intervention import HardIntervention
from robotorchan.causal.temporal import TemporalCausalObservation, TemporalGPStructuralCausalModel
from robotorchan.causal.temporal_proposal import TemporalCausalLogEI, propose_temporal_causal_batch


def records():
    result = []
    for i in range(5):
        t = i / 10
        x = 0.1 + 0.2 * i
        intervention = HardIntervention({"x": x}) if i == 2 else None
        observation = CausalObservation({"x": x, "y": x + t}, intervention=intervention)
        arrival = 0.9 if i == 4 else t
        result.append(TemporalCausalObservation(observation, t, arrival))
    return result


def test_temporal_causal_fit_and_sampling():
    graph = CausalGraph({"x": (), "y": ("x",)})
    model = TemporalGPStructuralCausalModel(graph, records(), decision_time=0.5)
    model.fit(optimizer_kwargs={"options": {"maxiter": 2}})
    assert len(model.mechanisms["x"].raw_train_X) == 3
    assert len(model.mechanisms["y"].raw_train_X) == 4
    torch.testing.assert_close(
        model.mechanisms["y"].raw_train_X[:, 0],
        torch.tensor([0.0, 0.1, 0.2, 0.3], dtype=torch.double),
    )
    candidate = torch.tensor([[[0.2], [0.8]]], dtype=torch.double)
    samples = model.sample_interventions(
        candidate,
        intervention_nodes=("x",),
        outcome="y",
        target_time=0.6,
        sample_shape=torch.Size([8]),
    )
    assert samples.shape == (8, 1, 2)
    assert torch.isfinite(samples).all()
    exact = model.sample_interventions(
        candidate,
        intervention_nodes=("x",),
        outcome="x",
        target_time=0.6,
        sample_shape=torch.Size([8]),
    )
    torch.testing.assert_close(exact, candidate.squeeze(-1).expand(8, 1, 2))


def test_temporal_causal_rejects_invalid_clocks_and_actions():
    graph = CausalGraph({"x": (), "y": ("x",)})
    with pytest.raises(ValueError, match="Arrival"):
        TemporalCausalObservation(CausalObservation({"x": 0.1}), 0.2, 0.1)
    with pytest.raises(ValueError, match="No arrived"):
        TemporalGPStructuralCausalModel(graph, records(), decision_time=-1.0)
    model = TemporalGPStructuralCausalModel(graph, records(), decision_time=0.5)
    candidate = torch.tensor([[0.2]], dtype=torch.double)
    with pytest.raises(ValueError, match="Target time"):
        model.sample_interventions(
            candidate, intervention_nodes=("x",), outcome="y", target_time=0.4
        )
    with pytest.raises(ValueError, match="original graph"):
        model.sample_interventions(
            candidate, intervention_nodes=("__time__",), outcome="y", target_time=0.6
        )


@pytest.mark.parametrize("kernel", ["exponential", "rbf", "periodic", "locally_periodic"])
def test_temporal_causal_kernel(kernel):
    graph = CausalGraph({"x": (), "y": ("x",)})
    options = {"lengthscale": 0.3}
    if kernel in {"periodic", "locally_periodic"}:
        options["period_length"] = 0.5
    model = TemporalGPStructuralCausalModel(
        graph,
        records(),
        decision_time=0.5,
        temporal_kernel=kernel,
        temporal_kernel_options=options,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 2}})
    X = torch.tensor([[0.6, 0.2], [0.7, 0.8]], dtype=torch.double)
    posterior = model.mechanisms["y"].posterior(X)
    assert posterior.mean.shape == (2, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("maximize", [True, False])
def test_temporal_causal_joint_improvement(q, maximize):
    graph = CausalGraph({"x": (), "y": ("x",)})
    model = TemporalGPStructuralCausalModel(graph, records(), decision_time=0.5)
    model.fit(optimizer_kwargs={"options": {"maxiter": 2}})
    X = torch.tensor([[[0.2], [0.8]], [[0.4], [0.6]]], dtype=torch.double)[:, :q]
    best_f = 0.3 if maximize else 1.0
    acq = TemporalCausalLogEI(
        model,
        intervention_nodes=("x",),
        outcome="y",
        target_time=0.6,
        best_f=best_f,
        maximize=maximize,
        mc_samples=16,
        seed=11,
    )
    with torch.no_grad():
        state = torch.random.get_rng_state()
        value = acq(X)
        assert torch.equal(torch.random.get_rng_state(), state)
        expected = []
        for row in X:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(11)
                samples = model.sample_interventions(
                    row,
                    intervention_nodes=("x",),
                    outcome="y",
                    target_time=0.6,
                    sample_shape=torch.Size([16]),
                )
            gain = samples - best_f if maximize else best_f - samples
            ei = gain.clamp_min(0).amax(-1).mean()
            expected.append(ei.clamp_min(torch.finfo(ei.dtype).tiny).log())
        torch.testing.assert_close(value, torch.stack(expected))
        torch.testing.assert_close(value, torch.stack([acq(row) for row in X]))
        torch.testing.assert_close(value.flip(0), acq(X.flip(0)))
    with pytest.raises(NotImplementedError, match="pending"):
        acq.set_X_pending(X[0])


@pytest.mark.parametrize("q", [1, 2])
def test_temporal_causal_budgeted_set_selection(q):
    graph = CausalGraph({"x": (), "z": (), "y": ("x", "z")})
    history = []
    for i in range(5):
        t = i / 10
        x, z = (i + 1) / 6, (5 - i) / 6
        observation = CausalObservation({"x": x, "z": z, "y": x + z * t})
        history.append(TemporalCausalObservation(observation, t, t))
    model = TemporalGPStructuralCausalModel(graph, history, decision_time=0.5)
    model.fit(optimizer_kwargs={"options": {"maxiter": 2}})
    options = dict(
        outcome="y",
        target_time=0.6,
        best_f=0.2,
        q=q,
        intervention_costs={frozenset({"x"}): 1.0, frozenset({"z"}): 4.0},
        raw_samples=4,
        mc_samples=8,
        seed=7,
    )
    groups = [("x",), ("z",)]
    bounds = {"x": (0.0, 1.0), "z": (0.0, 1.0)}
    result = propose_temporal_causal_batch(model, groups, bounds, budget=float(q), **options)
    assert len(result.interventions) == q
    assert result.target_time == 0.6
    assert result.total_cost == q
    assert math.isfinite(result.log_expected_improvement)
    assert result.ranking_score == pytest.approx(result.log_expected_improvement - math.log(q))
    for intervention in result.interventions:
        assert set(intervention.values) == {"x"}
        assert 0 <= intervention.values["x"] <= 1
    with pytest.raises(ValueError, match="No affordable"):
        propose_temporal_causal_batch(model, groups, bounds, budget=0.5, **options)
