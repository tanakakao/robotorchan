"""Integration checks for contextual and mixed intervention decisions."""

import math

import pytest
import torch

from robotorchan.causal.data import CausalObservation
from robotorchan.causal.graph import CausalGraph
from robotorchan.causal.temporal import TemporalCausalObservation, TemporalGPStructuralCausalModel
from robotorchan.causal.temporal_proposal import TemporalCausalLogEI, propose_temporal_causal_batch
from robotorchan.temporal.cost import TemporalScenarioCost


@pytest.fixture(scope="module")
def scm():
    graph = CausalGraph({"c": (), "x": (), "z": ("x", "c"), "y": ("z", "c")})
    history = []
    for i in range(6):
        t = i / 10
        c, x = (i % 3 + 1) / 4, (i + 1) / 7
        z = 0.4 * c + 0.6 * x
        y = z + c * t
        observation = CausalObservation({"c": c, "x": x, "z": z, "y": y})
        history.append(TemporalCausalObservation(observation, t, t))
    model = TemporalGPStructuralCausalModel(graph, history, decision_time=0.5)
    model.fit(optimizer_kwargs={"options": {"maxiter": 2}})
    return model


def test_context_and_masked_intervention_parity(scm):
    X = torch.tensor([[0.2], [0.8]], dtype=torch.double)
    kwargs = dict(
        intervention_nodes=("x",),
        outcome="y",
        target_time=0.6,
        context={"c": 0.4},
        sample_shape=torch.Size([16]),
    )
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        common = scm.sample_interventions(X, **kwargs)
        torch.manual_seed(13)
        masked = scm.sample_masked_interventions(
            X, torch.ones_like(X, dtype=torch.bool), **kwargs
        )
    torch.testing.assert_close(common, masked)
    assert common.shape == (16, 2)
    for context in ({"z": 0.4}, {"x": 0.4}, {"c": float("nan")}):
        with pytest.raises(ValueError, match="Context"):
            scm.sample_interventions(X, **{**kwargs, "context": context})


def test_mixed_mask_ignores_inactive_values_and_preserves_joint_ei(scm):
    X = torch.tensor([[0.2, 0.0], [0.0, 0.8]], dtype=torch.double)
    mask = torch.eye(2, dtype=torch.bool)
    changed = X.masked_fill(~mask, torch.nan)
    kwargs = dict(
        intervention_nodes=("x", "z"),
        outcome="y",
        target_time=0.6,
        context={"c": 0.4},
        sample_shape=torch.Size([16]),
    )
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        samples = scm.sample_masked_interventions(X, mask, **kwargs)
        torch.manual_seed(13)
        alternate = scm.sample_masked_interventions(changed, mask, **kwargs)
        torch.testing.assert_close(samples, alternate)
        assert samples.shape == (16, 2)
        assert torch.isfinite(samples).all()
        acq = TemporalCausalLogEI(
            scm,
            intervention_nodes=("x", "z"),
            outcome="y",
            target_time=0.6,
            best_f=0.1,
            context={"c": 0.4},
            mask=mask,
            mc_samples=16,
            seed=13,
        )
        expected = (samples - 0.1).clamp_min(0).amax(-1).mean()
        torch.testing.assert_close(acq(X), expected.clamp_min(torch.finfo(X.dtype).tiny).log())
        torch.testing.assert_close(acq(X), acq(changed))


@pytest.mark.parametrize("mixed_sets", [False, True])
@pytest.mark.parametrize("q", [1, 2])
def test_contextual_scenario_cost(scm, mixed_sets, q):
    def scenarios(X, paid):
        assert X.shape[-1] == 3
        assert paid.shape == (q, 1)
        assert paid.all()
        torch.testing.assert_close(X[..., 0], torch.full_like(X[..., 0], 0.6))
        x, z = X[..., 1], X[..., 2]
        assert (torch.isfinite(x) ^ torch.isfinite(z)).all()
        cost = torch.where(torch.isfinite(x), 1 + x.nan_to_num(), 5 + z.nan_to_num())
        return torch.stack((cost, 2 * cost), dim=0).unsqueeze(-1)

    groups = [("x",), ("z",)]
    bounds = {"x": (0.0, 1.0), "z": (0.0, 1.0)}
    options = dict(
        outcome="y",
        target_time=0.6,
        best_f=0.1,
        context={"c": 0.4},
        q=q,
        mixed_sets=mixed_sets,
        scenario_cost=TemporalScenarioCost(scenarios, confidence=0.95),
        raw_samples=4,
        mc_samples=8,
        seed=7,
    )
    result = propose_temporal_causal_batch(scm, groups, bounds, budget=4.0 * q, **options)
    assert len(result.interventions) == q
    assert all(set(item.values) == {"x"} for item in result.interventions)
    total = sum(1 + item.values["x"] for item in result.interventions)
    assert result.total_cost == pytest.approx(1.5 * total)
    assert result.reservation_cost == pytest.approx(2 * total)
    assert result.ranking_score == pytest.approx(
        result.log_expected_improvement - math.log(result.total_cost)
    )
    with pytest.raises(ValueError, match="No affordable"):
        propose_temporal_causal_batch(scm, groups, bounds, budget=0.5, **options)
