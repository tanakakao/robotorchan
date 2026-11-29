"""Replicate-noise prediction, uncertain scenarios and censored regression."""

import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.optim import optimize_acqf

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal import CensoredSingleTaskGP, censored_gaussian_log_prob
from robotorchan.temporal import (
    make_temporal_kernel,
    predicted_replicate_variance,
    replicate_log_variance_data,
    scenario_predictive_moments,
    temporal_replicates,
)


def test_replicate_log_noise_model():
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    X = t.repeat_interleave(4, dim=0)
    y = X.sin() + (0.1 + X) * X.new_tensor([-1, -0.5, 0.5, 1]).repeat(8)[:, None]
    data = temporal_replicates(X, y)
    nx, ny, nv = replicate_log_variance_data(data)
    torch.testing.assert_close(nv, torch.polygamma(1, t.new_tensor(1.5)).expand_as(nv))
    model = SingleTaskGP(nx, ny, train_Yvar=nv, covar_module=make_temporal_kernel("matern"))
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    query = t.new_tensor([[0.8], [1.1]])
    variance = predicted_replicate_variance(model, query)
    assert torch.isfinite(variance).all() and (variance > 0).all()
    torch.testing.assert_close(
        predicted_replicate_variance(model, query, replicate_count=4), variance / 4
    )


def test_scenario_moments_include_between_scenario_covariance():
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    model = SingleTaskGP(t, torch.sin(4 * t))
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    scenarios = t.new_tensor([[[0.1], [0.3]], [[0.4], [0.6]]]).requires_grad_()
    weights = t.new_tensor([0.3, 0.7])
    mean, cov = scenario_predictive_moments(model, scenarios, weights=weights)
    a, b = [model.posterior(x) for x in scenarios]
    expected = 0.3 * a.mean + 0.7 * b.mean
    delta = (a.mean - b.mean).squeeze(-1)
    expected_cov = 0.3 * a.distribution.covariance_matrix
    expected_cov = expected_cov + 0.7 * b.distribution.covariance_matrix
    expected_cov = expected_cov + 0.21 * torch.outer(delta, delta)
    torch.testing.assert_close(mean, expected)
    torch.testing.assert_close(cov, expected_cov)
    assert torch.isfinite(torch.autograd.grad(mean.sum() + cov.sum(), scenarios)[0]).all()


def test_censored_probability_and_gradient():
    f = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.double, requires_grad=True)
    lower = f.new_tensor([0, -float("inf"), 1, -1, 8])
    upper = f.new_tensor([0, -1, float("inf"), 1, 8.1])
    p = censored_gaussian_log_prob(f, lower, upper, f.new_ones(()))
    expected = f.new_tensor(
        [-0.9189385332046727, -1.8410216450092634, -1.8410216450092634, -0.381715146302126]
    )
    torch.testing.assert_close(p[:4], expected)
    assert torch.isfinite(p).all()
    assert torch.isfinite(torch.autograd.grad(p.sum(), f)[0]).all()


def test_censored_gp_fit_and_candidate():
    torch.manual_seed(96)
    t = torch.linspace(0, 1, 12, dtype=torch.double)[:, None]
    y = torch.sin(5 * t)
    lower, upper = y.clone(), y.clone()
    lower[y < -0.5] = -float("inf")
    upper[y < -0.5] = -0.5
    upper[y > 0.6] = float("inf")
    lower[y > 0.6] = 0.6
    model = CensoredSingleTaskGP(
        t,
        lower,
        upper,
        noise_scale=0.1,
        covar_module=make_temporal_kernel("matern"),
        num_inducing=6,
    )
    model.fit(steps=8)
    assert torch.isfinite(model.training_loss())
    p = model.posterior(t.new_tensor([[[0.2], [1.1]]]))
    assert p.mean.shape == (1, 2, 1)
    assert torch.isfinite(p.variance).all()
    acq = LogExpectedImprovement(model, best_f=0.6)
    candidate, value = optimize_acqf(
        acq,
        t.new_tensor([[1.01], [1.4]]),
        q=1,
        num_restarts=2,
        raw_samples=8,
        options={"maxiter": 5},
    )
    assert candidate.shape == (1, 1)
    assert torch.isfinite(value)
