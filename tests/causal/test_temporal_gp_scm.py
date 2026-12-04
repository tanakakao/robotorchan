import pytest
import torch

from robotorchan.causal.data import CausalObservation
from robotorchan.causal.graph import CausalGraph
from robotorchan.causal.intervention import HardIntervention
from robotorchan.causal.temporal import TemporalCausalObservation, TemporalGPStructuralCausalModel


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
