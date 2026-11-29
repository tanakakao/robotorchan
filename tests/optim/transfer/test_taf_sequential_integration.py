"""Real two-iteration sequential TAF optimization smoke test."""

import pytest
import torch
from botorch.models import SingleTaskGP

from robotorchan.optim.transfer.taf_joint import qTransferAcquisitionFunction
from robotorchan.optim.transfer.taf_sequential import propose_taf_candidate


def test_taf_sequential_two_iterations():
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    x = torch.tensor([[0.0], [0.4], [1.0]], dtype=torch.double)

    def objective(values):
        return -((values - 0.7) ** 2)

    y = objective(x)
    source = SingleTaskGP(x, objective(x - 0.1))
    weights = torch.tensor([0.5, 0.5], dtype=torch.double)

    for iteration in range(2):
        candidate = propose_taf_candidate(
            [source],
            x,
            y,
            bounds,
            weights,
            raw_samples=16,
            num_restarts=2,
            seed=iteration,
        )
        assert candidate.shape == (1, 1)
        assert torch.isfinite(candidate).all()
        assert bool(((candidate >= bounds[0]) & (candidate <= bounds[1])).all())
        x = torch.cat([x, candidate], dim=0)
        y = torch.cat([y, objective(candidate)], dim=0)

    assert x.shape == (5, 1)
    assert y.shape == (5, 1)


@pytest.mark.parametrize("maximize", [True, False])
def test_joint_taf_pending_matches_explicit_batch(maximize):
    torch.manual_seed(19)
    x = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    y = -(x - 0.7).square()
    target = SingleTaskGP(x, y).eval()
    source = SingleTaskGP(x, -(x - 0.3).square()).eval()
    acq = qTransferAcquisitionFunction(
        [source],
        target,
        x.new_tensor([0.4, 0.6]),
        best_f=float(y.max() if maximize else y.min()),
        maximize=maximize,
        mc_samples=32,
    )
    candidates = x.new_tensor([[[0.25]], [[0.75]]])
    pending = x.new_tensor([[0.5]])
    combined = torch.cat([candidates, pending.expand(2, 1, 1)], dim=-2)
    assert acq.X_pending is None
    with torch.no_grad():
        expected = acq(combined)
        acq.set_X_pending(pending)
        actual = acq(candidates)
        torch.testing.assert_close(actual, expected)
        acq.set_X_pending(None)
        assert acq.X_pending is None
        assert torch.isfinite(acq(candidates)).all()
    assert acq.target_qei.X_pending is None


@pytest.mark.parametrize("batch_strategy", ["sequential", "joint"])
def test_real_mixed_taf_q_two(batch_strategy):
    x = torch.tensor(
        [[0.05, 0.0], [0.4, 0.0], [0.9, 0.0], [0.1, 1.0], [0.55, 1.0], [0.95, 1.0]],
        dtype=torch.double,
    )
    y = -(x[:, :1] - 0.7).square() + 0.1 * x[:, 1:]
    bounds = x.new_tensor([[0.0, 0.0], [1.0, 1.0]])
    candidate = propose_taf_candidate(
        [],
        x,
        y,
        bounds,
        x.new_ones(1),
        q=2,
        batch_strategy=batch_strategy,
        cat_dims=[1],
        fixed_features_list=[{1: 0.0}, {1: 1.0}],
        raw_samples=16,
        num_restarts=2,
        mc_samples=32,
        seed=19,
    )
    assert candidate.shape == (2, 2)
    assert torch.isfinite(candidate).all()
    assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()
    assert torch.isin(candidate[:, 1], x.new_tensor([0.0, 1.0])).all()
