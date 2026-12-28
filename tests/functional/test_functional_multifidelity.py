"""Differentiate simulator fidelity, observation masks and physical grids."""

import runpy
from pathlib import Path

import pytest
import torch

from robotorchan.acquisition.active_learning.functional import CurveKnowledgeGradient
from robotorchan.functional import FunctionalData, coordinate_posterior, make_functional_output_gp
from robotorchan.models import SingleTaskMultiFidelityGP


@pytest.fixture
def observations():
    t = torch.tensor([0.0, 0.3, 1.0], dtype=torch.double)
    x = t.new_tensor([[0, 1], [0.5, 0.25], [1, 1]])
    blocks = [
        FunctionalData(t, t[None], noise_variance=t.new_full((1, 3), 0.001)),
        FunctionalData(
            t[[0, 2]], t.new_tensor([[0.3, 1.4]]), noise_variance=t.new_full((1, 2), 0.02)
        ),
        FunctionalData(
            t,
            t.new_tensor([[1.0, 2.0, torch.nan]]),
            mask=torch.tensor([[True, True, False]]),
            noise_variance=t.new_full((1, 3), 0.003),
        ),
    ]
    return t, x, blocks


def test_independent_fidelity_and_observation_layout(observations):
    t, x, blocks = observations
    model = make_functional_output_gp(x, blocks, data_fidelity=1)
    assert isinstance(model, SingleTaskMultiFidelityGP)
    rows = model.raw_train_X
    assert rows.shape == (7, 3)
    torch.testing.assert_close(rows[:, 1], t.new_tensor([1, 1, 1, 0.25, 0.25, 1, 1]))
    torch.testing.assert_close(rows[:, 2], t.new_tensor([0, 0.3, 1, 0, 1, 0, 0.3]))
    torch.testing.assert_close(
        model.raw_train_Yvar.flatten(), t.new_tensor([0.001] * 3 + [0.02] * 2 + [0.003] * 2)
    )
    with pytest.raises(ValueError, match="column"):
        make_functional_output_gp(x, blocks, data_fidelity=2)
    with pytest.raises(ValueError, match="fidelity"):
        make_functional_output_gp(x * 2, blocks, data_fidelity=1)


def test_scalar_sensor_knowledge_gradient_matches_conditional_risk(observations):
    t, x, blocks = observations
    model = make_functional_output_gp(x, blocks, data_fidelity=1)
    ref = t.new_tensor([[0.28, 1.0], [0.41, 1.0], [0.55, 1.0]])
    target = t + 0.4
    query = t.new_tensor([[[0.32, 0.25]], [[0.59, 1.0]]], requires_grad=True)

    def build(cost):
        return CurveKnowledgeGradient(
            model,
            ref,
            t,
            target,
            mask=torch.tensor([[False, True, False]]),
            noise_variance=0.02,
            cost=cost,
            seed=11,
        )

    acq = build(1.0)
    score = acq(query)
    torch.testing.assert_close(build(4.0)(query), score / 4)
    assert (score >= 0).all() and score.max() > 0
    assert torch.isfinite(torch.autograd.grad(score.sum(), query)[0]).all()
    for point, actual in zip(query, score, strict=True):
        joint = coordinate_posterior(model, torch.cat([point, ref]), t)
        cov = joint.distribution.covariance_matrix
        mean = joint.mean[1:]
        var = cov.diagonal()[3:].reshape_as(mean)
        best = torch.trapezoid((mean - target).square() + var, t).argmin()
        scale = (cov[1, 1] + 0.02).sqrt()
        delta = cov[1, 3:].reshape_as(mean) / scale
        future = mean + acq.normals[:, :, None] * delta
        loss = torch.trapezoid((future - target).square() + var - delta.square(), t)
        torch.testing.assert_close(actual, (loss[:, best] - loss.min(-1).values).mean())


def test_invalid_cost_or_mask(observations):
    t, x, blocks = observations
    model = make_functional_output_gp(x, blocks, data_fidelity=1)
    with pytest.raises(ValueError, match="cost"):
        CurveKnowledgeGradient(model, x, t, t, noise_variance=0.01, cost=0)
    with pytest.raises(ValueError, match="reading"):
        CurveKnowledgeGradient(
            model, x, t, t, noise_variance=0.01, mask=torch.zeros(1, 3, dtype=torch.bool)
        )


def test_coarse_grid_aliases_even_at_target_fidelity():
    t = torch.linspace(0, 1, 9, dtype=torch.double)
    signal = torch.sin(4 * torch.pi * t)
    coarse = FunctionalData(t[::2], signal[None, ::2])
    restored = coarse.interpolate(t)[0, :, 0]
    assert restored.abs().max() < 1e-12
    torch.testing.assert_close(torch.trapezoid((signal - restored).square(), t), t.new_tensor(0.5))


def test_matched_budget():
    run = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "examples" / "functional_multifidelity.py")
    )["run"]
    for policy in ("high", "interpolation", "bo", "al"):
        report = run(policy)
        assert report["cost"] == sum((4, 2, 1)[a] for _, a in report["history"]) == 12
        assert report["history"][:2] == [(0, 0), (8, 0)]
        assert 0 <= report["rmse"] < 1 and 0 <= report["regret"] < 1
