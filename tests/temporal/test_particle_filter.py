"""Particle filtering, linear reference and conditional GP transition integration."""

import pytest
import torch

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal import GPStateSpaceModel
from robotorchan.temporal import bootstrap_particle_filter, matern_state_space


def test_particle_filter_scalar_reference_and_missing():
    dtype = torch.double
    rng = torch.Generator().manual_seed(74)
    particles = torch.randn(16000, 1, dtype=dtype, generator=rng)
    observations = torch.tensor([[0.8], [float("nan")]], dtype=dtype)

    def transition(x, _i, _rng):
        return x

    def log_prob(x, y, _i):
        return -0.5 * (x[:, 0] - y[0]).square() / 0.5

    result = bootstrap_particle_filter(
        particles,
        observations,
        transition=transition,
        observation_log_prob=log_prob,
        resample_threshold=0,
        generator=rng,
    )
    torch.testing.assert_close(
        result.mean[:, 0], particles.new_full((2,), 0.8 / 1.5), atol=0.035, rtol=0
    )
    torch.testing.assert_close(
        result.covariance[:, 0, 0], particles.new_full((2,), 1 / 3), atol=0.035, rtol=0
    )
    torch.testing.assert_close(result.weights[0], result.weights[1])
    torch.testing.assert_close(result.weights.sum(dim=-1), particles.new_ones(2))


def test_gp_transition_with_controls_and_partial_observations():
    rng = torch.Generator().manual_seed(75)
    X = torch.rand(20, 3, dtype=torch.double, generator=rng)
    Y = torch.stack((0.6 * X[:, 0] + X[:, 2], 0.4 * X[:, 1]), dim=-1)
    gp = SingleTaskGP(X, Y)
    gp.fit(optimizer_kwargs={"options": {"maxiter": 10}})
    model = GPStateSpaceModel(
        gp,
        torch.eye(2, dtype=X.dtype),
        X.new_tensor([0.03, 0.04]),
        X.new_tensor([0.01, 0.01]),
    )
    initial = torch.rand(128, 2, dtype=X.dtype, generator=rng)
    y = X.new_tensor([[0.4, 0.3], [0.7, float("nan")], [float("nan"), float("nan")]])
    controls = X.new_tensor([[0.5], [0.2]])
    result = model.filter(initial, y, controls=controls, generator=rng)
    assert result.particles.shape == (3, 128, 2)
    assert result.mean.shape == (3, 2)
    assert torch.isfinite(result.mean).all()
    assert torch.isfinite(result.log_likelihood)
    assert (result.effective_sample_size <= 128.00001).all()
    prefix = model.filter(
        initial, y[:2], controls=controls[:1], generator=torch.Generator().manual_seed(76)
    )
    full = model.filter(initial, y, controls=controls, generator=torch.Generator().manual_seed(76))
    torch.testing.assert_close(prefix.mean, full.mean[:2])


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_small_interval_diffusion_and_semigroup(nu):
    ell = torch.tensor(0.8, dtype=torch.double, requires_grad=True)
    system = matern_state_space(ell, ell.new_tensor(1.2), nu=nu)
    dt = ell.new_tensor(1e-9)
    A, Q = system.discretize(dt)
    assert torch.linalg.eigvalsh(Q).min() >= -1e-18
    torch.testing.assert_close(Q / dt, system.diffusion, atol=1e-6, rtol=1e-6)
    B, R = system.discretize(2 * dt)
    torch.testing.assert_close(B, A @ A)
    torch.testing.assert_close(R, A @ Q @ A.T + Q, atol=1e-16, rtol=1e-6)
    assert torch.isfinite(torch.autograd.grad(Q.sum(), ell)[0])
