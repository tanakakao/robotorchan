"""Colored measurement error model: exact conditioning and candidate selection."""

import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.kernels import MaternKernel

from robotorchan.models.temporal import ColoredNoiseStateSpaceGP


def test_colored_noise_model_matches_dense_and_fits():
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    y = torch.sin(4 * t)
    y[2] = torch.nan
    model = ColoredNoiseStateSpaceGP(
        t,
        y,
        lengthscale=0.4,
        outputscale=1.2,
        noise_variance=0.03,
        mean=0.0,
        error_lengthscale=0.1,
        error_variance=0.2,
    )
    kf = MaternKernel(nu=1.5).double()
    kf.lengthscale = 0.4
    ke = MaternKernel(nu=0.5).double()
    ke.lengthscale = 0.1
    mask = torch.isfinite(y[:, 0])
    train = t[mask]
    C = 1.2 * kf(train).to_dense() + 0.2 * ke(train).to_dense()
    C = C + 0.03 * torch.eye(len(train), dtype=t.dtype)
    for query in (t.new_tensor([[0.2], [1.2]]), t.new_tensor([[1.1], [1.3]])):
        cross_f = 1.2 * kf(query, train).to_dense()
        cross_e = 0.2 * ke(query, train).to_dense()
        expected_mean = cross_f @ torch.linalg.solve(C, y[mask])
        expected_cov = 1.2 * kf(query).to_dense() - cross_f @ torch.linalg.solve(C, cross_f.T)
        p = model.posterior(query)
        torch.testing.assert_close(p.mean, expected_mean, atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(p.distribution.covariance_matrix, expected_cov)
        comp = model.component_posterior(query)
        expected_cross = -cross_f @ torch.linalg.solve(C, cross_e.T)
        torch.testing.assert_close(comp.distribution.covariance_matrix[::2, 1::2], expected_cross)
        obs = model.posterior(query, observation_noise=True)
        cross = cross_f + cross_e
        expected_obs = 1.2 * kf(query).to_dense() + 0.2 * ke(query).to_dense()
        expected_obs = expected_obs - cross @ torch.linalg.solve(C, cross.T)
        expected_obs = expected_obs + 0.03 * torch.eye(len(query), dtype=t.dtype)
        torch.testing.assert_close(obs.distribution.covariance_matrix, expected_obs)
    before = model.log_likelihood().detach()
    model.fit(steps=5)
    assert model.log_likelihood() >= before - 1e-8
    torch.testing.assert_close(model.error_variance, t.new_tensor(0.2))
    acq = LogExpectedImprovement(model, best_f=y[mask].max())
    candidate, score = optimize_acqf(
        acq, t.new_tensor([[1.01], [1.4]]), q=1, num_restarts=2, raw_samples=8
    )
    assert candidate.shape == (1, 1)
    assert torch.isfinite(score)


def test_learned_error_with_fixed_white_noise():
    t = torch.linspace(0, 1, 7, dtype=torch.double)[:, None]
    model = ColoredNoiseStateSpaceGP(
        t,
        t.sin(),
        torch.full_like(t, 0.02),
        error_lengthscale=0.1,
        error_variance=0.1,
        learn_error=True,
    )
    model.fit(steps=3)
    p = model.posterior(t[:2], observation_noise=torch.full_like(t[:2], 0.02))
    assert torch.isfinite(p.mean).all()
    assert torch.isfinite(p.variance).all()
