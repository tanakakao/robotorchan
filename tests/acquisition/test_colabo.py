import pytest
import torch

from robotorchan.acquisition.colabo import colabo_expected_improvement, colabo_log_weights
from robotorchan.models import SingleTaskGP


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
