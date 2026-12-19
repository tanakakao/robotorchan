"""Posterior sensitivity tests for joint sampling and numerical uncertainty."""

import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.models.deterministic import GenericDeterministicModel
from botorch.models.model import Model
from torch.distributions import Independent, Uniform

from robotorchan.sensitivity import posterior_sobol_indices


def _law(d):
    return Independent(
        Uniform(torch.zeros(d, dtype=torch.double), torch.ones(d, dtype=torch.double)), 1
    )


class _LinearPosterior:
    """A simulated GP with independent standard-normal linear coefficients."""

    def __init__(self, x):
        self.x = x
        self.mean = x.new_zeros((len(x), 1))

    def rsample(self, sample_shape):
        weights = torch.randn(*sample_shape, 2, dtype=self.x.dtype, device=self.x.device)
        return (weights @ self.x[:, :2].mT).unsqueeze(-1)


class _LinearModel(Model):
    def __init__(self):
        super().__init__()
        self.calls = 0

    @property
    def num_outputs(self):
        return 1

    def posterior(self, X, output_indices=None, observation_noise=False, posterior_transform=None):
        assert X.ndim == 2
        assert not observation_noise
        assert torch.unique(X, dim=0).shape == X.shape
        self.calls += 1
        return _LinearPosterior(X)


def test_joint_linear_posterior_and_error_components():
    model = _LinearModel().eval()
    result = posterior_sobol_indices(model, _law(3), n_paths=256, seed=33)
    assert model.calls == 1
    assert result.first_order_samples.shape == (256, 3)
    assert result.total_order_interval.shape == (2, 3)
    # For each linear path, S1 = w1^2/(w1^2+w2^2), S2 = 1-S1.
    # Symmetry gives E[S1]=E[S2]=0.5; the third dimension is inactive.
    torch.testing.assert_close(
        result.total_order_mean,
        torch.tensor([0.5, 0.5, 0.0], dtype=torch.double),
        atol=0.1,
        rtol=0,
    )
    torch.testing.assert_close(
        result.total_order_samples.sum(dim=-1),
        torch.ones(256, dtype=torch.double),
        atol=0.08,
        rtol=0,
    )
    torch.testing.assert_close(
        result.first_order_samples, result.total_order_samples, atol=0.12, rtol=0
    )
    assert (result.total_order_samples[:, 2] == 0).all()
    assert (result.total_order_integration_se[:, 2] == 0).all()
    assert (result.total_order_std[:2] > 0.2).all()
    assert (result.total_order_integration_se[:, :2].mean(dim=0) < 0.05).all()
    assert (result.total_order_interval[1] >= result.total_order_interval[0]).all()
    torch.testing.assert_close(result.total_order_posterior_mc_se, result.total_order_std / 16)


def test_seed_reproducibility_and_global_rng_isolation():
    model = _LinearModel().eval()
    state = torch.random.get_rng_state()
    first = posterior_sobol_indices(model, _law(2), 32, n_paths=16, seed=42)
    second = posterior_sobol_indices(model, _law(2), 32, n_paths=16, seed=42)
    assert torch.equal(first.first_order_samples, second.first_order_samples)
    assert torch.equal(first.total_order_integration_se, second.total_order_integration_se)
    assert torch.equal(state, torch.random.get_rng_state())


def test_native_gp_output_selection_and_single_dimension():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(x, torch.cat([x.sin(), x.cos()], dim=-1)).eval()
    with pytest.raises(ValueError, match="output_index"):
        posterior_sobol_indices(model, _law(1), 32)
    result = posterior_sobol_indices(
        model, _law(1), 32, n_paths=16, n_replicates=2, output_index=1, seed=4
    )
    assert result.n_joint_points <= 128
    assert result.total_order_samples.shape == (16, 1)
    assert torch.isfinite(result.first_order_interval).all()
    torch.testing.assert_close(result.total_order_mean, x.new_ones(1), atol=0.2, rtol=0)


def test_selected_output_targets_correct_coordinate():
    model = GenericDeterministicModel(lambda x: x, num_outputs=2).eval()
    for index in (0, 1):
        result = posterior_sobol_indices(
            model, _law(2), 64, n_paths=8, n_replicates=2, output_index=index, seed=42
        )
        expected = torch.eye(2, dtype=torch.double)[index]
        torch.testing.assert_close(result.total_order_mean, expected, atol=0.1, rtol=0)
        assert (result.total_order_samples[:, 1 - index] == 0).all()
    with pytest.raises(ValueError, match="max_joint_points"):
        posterior_sobol_indices(
            model, _law(2), 64, n_replicates=2, output_index=0, max_joint_points=512
        )


def test_argument_guards():
    model = _LinearModel().eval()
    with pytest.raises(ValueError, match="max_joint_points"):
        posterior_sobol_indices(model, _law(2), 4096)
    assert model.calls == 0
    with pytest.raises(ValueError, match="replicates"):
        posterior_sobol_indices(model, _law(2), n_replicates=1)
    with pytest.raises(ValueError, match="credible_level"):
        posterior_sobol_indices(model, _law(2), credible_level=1.0)
    with pytest.raises(ValueError, match="power of two"):
        posterior_sobol_indices(model, _law(2), 33)
    with pytest.raises(ValueError, match="evaluation mode"):
        posterior_sobol_indices(model.train(), _law(2))
