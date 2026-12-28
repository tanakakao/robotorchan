"""Gaussian conditioning checks for full, partial and profile experiments."""

import runpy
from pathlib import Path

import pytest
import torch
from botorch.models import SingleTaskGP

from robotorchan.acquisition.active_learning.functional import qFunctionalVariance
from robotorchan.acquisition.decoupled import qDecoupledActiveLearning
from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    coordinate_posterior,
    make_functional_output_gp,
)
from robotorchan.models.heterogeneous import HeterogeneousModel


@pytest.fixture
def data():
    t = torch.tensor([0.0, 0.2, 1.0], dtype=torch.double)
    x = t.new_tensor([[0.0], [0.4], [0.75], [1.0]])
    y = x * t + torch.cos(x + t)
    return t, x, y


def test_basis_local_and_joint_reduction(data):
    t, x, y = data
    basis = FunctionalBasis.fit_fpca(t, y, 2)
    model = make_functional_output_gp(x, FunctionalData(t, y), basis=basis)
    local = qFunctionalVariance(model, t, noise_variance=0.1)
    query = t.new_tensor([[[0.15]], [[0.62]]], requires_grad=True)
    expected = torch.trapezoid(model.posterior(query).variance, t).squeeze(-1)
    torch.testing.assert_close(local(query), expected)
    ref = t.new_tensor([[0.1], [0.5]])
    acq = qFunctionalVariance(model, t, reference_points=ref, noise_variance=0.1)
    score = acq(query)
    assert (score > 0).all()
    assert torch.isfinite(torch.autograd.grad(score.sum(), query)[0]).all()
    duplicate = query.expand(-1, 2, -1)
    assert (acq(duplicate) < score).all()


def test_partial_batch_conditional_variance_against_direct_solve(data):
    t, x, y = data
    model = make_functional_output_gp(x, FunctionalData(t, y))
    points = t.new_tensor([[0.12], [0.55], [0.63], [0.27], [0.94]])
    pending, query, ref = points[:1], points[1:3], points[3:]
    mask = torch.tensor([[True, False, True], [False, True, False]])
    noise = t.new_tensor([0.02, 0.04, 0.03])
    price = t.new_tensor([1, 2, 4])
    acq = qFunctionalVariance(
        model,
        t,
        coordinates=True,
        reference_points=ref,
        reference_weights=t.new_tensor([1, 3]),
        noise_variance=noise,
        cost=price,
        X_pending=pending,
        pending_mask=torch.tensor([[False, True, False]]),
        X_evaluation_mask=mask,
    )
    joint = coordinate_posterior(model, points, t).distribution.covariance_matrix

    def remaining(indices):
        cross = joint[indices, 9:]
        obs = joint[indices][:, indices] + torch.diag(noise.repeat(5)[indices])
        updated = joint[9:, 9:] - cross.T @ torch.linalg.solve(obs, cross)
        return torch.trapezoid(updated.diagonal().reshape(2, 3), t)

    drop = remaining([1]) - remaining([1, 3, 5, 7])
    expected = drop @ t.new_tensor([0.25, 0.75]) / 7
    torch.testing.assert_close(acq(query).squeeze(), expected)


def test_sensor_selection_and_masks(data):
    t, x, y = data
    model = make_functional_output_gp(x, FunctionalData(t, y))
    pool = t.new_tensor([[0.18], [0.71]])
    cost = t.new_tensor([2, 3, 1])
    acq = qFunctionalVariance(
        model, t, coordinates=True, reference_points=pool, noise_variance=0.05, cost=cost
    )
    scores = acq.measurement_scores(pool)
    for j in range(3):
        mask = torch.arange(3)[None] == j
        single = qFunctionalVariance(
            model,
            t,
            coordinates=True,
            reference_points=pool,
            noise_variance=0.05,
            cost=cost,
            X_evaluation_mask=mask,
        )
        torch.testing.assert_close(scores[:, j], single(pool[:, None]))
    seen = torch.tensor([[True, False, False], [False, False, False]])
    acq.set_X_pending(pool[1:], seen[:1])
    values = acq.measurement_scores(pool, observed=seen)
    assert values[:, 0].isneginf().all()
    assert values[:, 1:].isfinite().all()
    with pytest.raises(ValueError, match="No available"):
        acq.measurement_scores(pool, observed=torch.ones_like(seen))
    acq.set_X_pending(None)
    torch.testing.assert_close(acq.measurement_scores(pool), scores)


def test_node_major_channels_and_noise(data):
    t, x, y = data
    model = SingleTaskGP(x, torch.stack((y, 2 * y), dim=-1).flatten(1))
    pool = t.new_tensor([[0.15], [0.88]])

    def scores(noise):
        acq = qFunctionalVariance(
            model,
            t,
            reference_points=pool,
            noise_variance=noise,
            channel_weights=t.new_tensor([1, 0]),
        )
        return acq.measurement_scores(pool)

    low = scores(0.01)
    assert (low[:, ::2] > scores(1.0)[:, ::2]).all()
    torch.testing.assert_close(low[:, 1::2], torch.zeros_like(low[:, 1::2]))


def test_decoupled_sensor_rows(data):
    t, x, y = data
    models = [make_functional_output_gp(x, FunctionalData(t, a)) for a in (y, 2 * y)]
    components = [
        qFunctionalVariance(m, t, coordinates=True, reference_points=x, noise_variance=0.01)
        for m in models
    ]
    mask = torch.eye(2, dtype=torch.bool)
    acq = qDecoupledActiveLearning(
        HeterogeneousModel(*models), components, mask, t.new_tensor([1, 2])
    )
    pool = t.new_tensor([[0.21], [0.64]])
    expected = components[0](pool[:1]) + 2 * components[1](pool[1:])
    torch.testing.assert_close(acq(pool), expected)


def test_invalid_observation_contracts(data):
    t, x, y = data
    model = make_functional_output_gp(x, FunctionalData(t, y))
    with pytest.raises(ValueError, match="cost"):
        qFunctionalVariance(model, t, noise_variance=0.1, cost=-1)
    with pytest.raises(ValueError, match="noise"):
        qFunctionalVariance(model, t, noise_variance=0)
    local = qFunctionalVariance(model, t, coordinates=True, noise_variance=0.1)
    with pytest.raises(ValueError, match="global IVR"):
        local.measurement_scores(x)
    with pytest.raises(ValueError, match="boolean mask"):
        local.set_X_pending(x, y)


def test_functional_al_example(capsys):
    path = Path(__file__).resolve().parents[2] / "examples" / "functional_al.py"
    with torch.random.fork_rng(devices=[]):
        runpy.run_path(str(path), run_name="__main__")
    output = capsys.readouterr().out
    assert output.count("Reading") == 2
    assert "Local" in output and "Global" in output and "Ramp endpoints" in output
