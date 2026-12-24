import pytest
import torch

from robotorchan.acquisition import (
    create_acquisition,
    get_acquisition_builder,
    make_colabo_acquisition,
)
from robotorchan.acquisition.colabo import (
    colabo_expected_improvement,
    colabo_log_weights,
    select_colabo_candidates,
)
from robotorchan.configuration import build_component
from robotorchan.models import SingleTaskGP
from robotorchan.optim import optimize_acqf


def test_colabo_reference():
    paths = torch.tensor([[3.0, 1.0], [0.0, 4.0], [2.0, 1.0]], dtype=torch.double)
    x = paths.new_tensor([[0.0], [1.0]])
    weights = colabo_log_weights(
        paths,
        x,
        location_log_prior=lambda z: z[..., 0] * 2,
        value_log_prior=lambda v: -v,
    )
    expected = paths.new_tensor([-3.0, -2.0, -2.0]).softmax(dim=0)
    torch.testing.assert_close(weights.exp(), expected)
    ei = colabo_expected_improvement(paths, weights, best_f=1.0)
    torch.testing.assert_close(ei, expected @ (paths - 1).clamp_min(0))


def test_colabo_joint_gp_samples_and_neutral_belief():
    x = torch.linspace(0, 1, 5, dtype=torch.double)[:, None]
    model = SingleTaskGP(x[::2], -(x[::2] - 0.7).square()).eval()
    with torch.random.fork_rng():
        torch.manual_seed(4)
        paths = model.posterior(x).rsample(torch.Size([64])).squeeze(-1)
    weights = colabo_log_weights(paths, x)
    ei = colabo_expected_improvement(paths, weights, best_f=-0.1)
    torch.testing.assert_close(ei, (paths + 0.1).clamp_min(0).mean(dim=0))
    biased = colabo_log_weights(paths, x, location_log_prior=lambda z: -10 * z[:, 0].square())
    assert torch.isfinite(colabo_expected_improvement(paths, biased, best_f=-0.1)).all()
    torch.testing.assert_close(biased.exp().sum(), paths.new_tensor(1.0))


def test_colabo_rejects_impossible_belief():
    x = torch.tensor([[0.0], [1.0]])
    with pytest.raises(ValueError, match="No posterior paths"):
        colabo_log_weights(
            x.T,
            x,
            value_log_prior=lambda v: torch.full_like(v, -torch.inf),
        )


def test_colabo_batch_selection_and_eligibility():
    x = torch.linspace(0, 1, 7, dtype=torch.double)[:, None]
    model = SingleTaskGP(x[::2], -(x[::2] - 0.7).square()).eval()
    eligible = torch.ones(len(x), dtype=torch.bool)
    eligible[0] = False
    kwargs = dict(best_f=-0.1, num_samples=64, seed=5, eligible=eligible)
    single = select_colabo_candidates(model, x, **kwargs)
    batch = select_colabo_candidates(model, x, q=3, **kwargs)
    torch.testing.assert_close(single.indices, batch.indices[:1])
    torch.testing.assert_close(single.effective_sample_size, x.new_tensor(64.0))
    torch.testing.assert_close(single.batch_ei, single.marginal_ei[single.indices[0]])
    assert batch.indices.unique().numel() == 3
    assert eligible[batch.indices].all()
    assert batch.batch_ei >= single.batch_ei
    torch.testing.assert_close(batch.candidates, x[batch.indices])
    biased = select_colabo_candidates(
        model, x, location_log_prior=lambda z: -20 * z[:, 0].square(), **kwargs
    )
    assert 1 <= biased.effective_sample_size <= 64
    assert biased.effective_sample_size < single.effective_sample_size
    torch.testing.assert_close(biased.log_weights.exp().sum(), x.new_tensor(1.0))


def test_continuous_colabo_pathwise_batch_and_optimizer():
    x = torch.linspace(0.1, 0.9, 5, dtype=torch.double)[:, None]
    y = -(x - 0.7).square()
    model = SingleTaskGP(x, y).eval()
    bounds = x.new_tensor([[0.0], [1.0]])
    with torch.random.fork_rng():
        torch.manual_seed(5)
        assert get_acquisition_builder("make_colabo_acquisition") is make_colabo_acquisition
        acq = create_acquisition(
            "make_colabo_acquisition",
            model,
            bounds,
            best_f=y.max(),
            num_samples=4,
            raw_samples=16,
            num_restarts=2,
            location_log_prior=lambda z: -4 * (z[..., 0] - 0.8).square(),
            value_log_prior=lambda v: -v.square(),
        )
    query = x.new_tensor([[[0.2], [0.8]], [[0.4], [0.7]]]).requires_grad_()
    with torch.random.fork_rng():
        torch.manual_seed(5)
        configured = build_component(
            {
                "version": 1,
                "kind": "acquisition",
                "type": "ColaBO",
                "params": {
                    "model": {"$ref": "model"},
                    "bounds": bounds.tolist(),
                    "best_f": y.max().item(),
                    "num_samples": 4,
                    "raw_samples": 16,
                    "num_restarts": 2,
                    "location_log_prior": {"$ref": "location"},
                    "value_log_prior": {"$ref": "value"},
                },
            },
            references={
                "model": model,
                "location": lambda z: -4 * (z[..., 0] - 0.8).square(),
                "value": lambda v: -v.square(),
            },
        )
    assert type(configured) is type(acq)
    torch.testing.assert_close(configured(query), acq(query))
    paths = acq.paths(query.reshape(-1, 1)).reshape(4, 2, 2)
    expected = (
        acq.log_weights.exp()[:, None] * (paths.max(dim=-1).values - y.max()).clamp_min(0)
    ).sum(dim=0)
    torch.testing.assert_close(acq(query), expected)
    torch.testing.assert_close(acq(query), acq(query))
    assert torch.isfinite(torch.autograd.grad(acq(query).sum(), query)[0]).all()
    assert ((acq.optimal_inputs >= bounds[0]) & (acq.optimal_inputs <= bounds[1])).all()
    assert 1 - 1e-8 <= acq.effective_sample_size <= 4 + 1e-8
    candidate, score = optimize_acqf(
        acq, bounds, q=2, num_restarts=2, raw_samples=8, options={"maxiter": 5}
    )
    assert candidate.shape == (2, 1)
    assert torch.isfinite(score).all()
