"""Joint posterior and acquisition contracts for StateSpaceMaternGP."""

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import MaternKernel, ScaleKernel

from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.models.temporal import StateSpaceMaternGP


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
@pytest.mark.parametrize("future_only", [True, False])
def test_joint_posterior_matches_dense_reference(nu, future_only):
    t = torch.tensor([0.0, 0.1, 0.4, 0.8, 1.0], dtype=torch.double)[:, None]
    y = t.sin()
    y[2] = float("nan")
    model = StateSpaceMaternGP(
        t, y, nu=nu, lengthscale=0.4, outputscale=1.2, noise_variance=0.08, mean=0.0
    )
    if future_only:
        query = t.new_tensor([[1.4], [1.0], [1.2]])
    else:
        query = t.new_tensor([[0.7], [1.2], [0.1]])
    query = query.requires_grad_()
    p = model.posterior(query)
    kernel = ScaleKernel(MaternKernel(nu=nu)).double()
    kernel.base_kernel.lengthscale = 0.4
    kernel.outputscale = 1.2
    mask = torch.isfinite(y[:, 0])
    observed = t[mask]
    K = kernel(observed).to_dense() + 0.08 * torch.eye(len(observed), dtype=t.dtype)
    cross = kernel(query, observed).to_dense()
    expected_mean = cross @ torch.linalg.solve(K, y[mask])
    expected_cov = kernel(query).to_dense() - cross @ torch.linalg.solve(K, cross.T)
    torch.testing.assert_close(p.mean, expected_mean, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(p.distribution.covariance_matrix, expected_cov, atol=1e-7, rtol=1e-7)
    assert torch.isfinite(torch.autograd.grad(p.mean.sum() + p.variance.sum(), query)[0]).all()
    repeated = query[[0, 0, 1]]
    duplicate_p = model.posterior(repeated)
    cov = duplicate_p.distribution.covariance_matrix
    torch.testing.assert_close(cov[0], cov[1], atol=1e-7, rtol=1e-7)


def test_fit_batch_sampling_and_acquisitions():
    torch.manual_seed(74)
    X = torch.linspace(0, 1, 12, dtype=torch.double)[:, None]
    Y = torch.sin(6 * X)
    model = StateSpaceMaternGP(X, Y, nu=1.5)
    before = model.log_likelihood().detach()
    model.fit(steps=15)
    assert model.log_likelihood() >= before - 1e-9
    query = X.new_tensor([[[1.1], [1.4]], [[1.5], [1.2]]])
    p = model.posterior(query)
    assert p.mean.shape == (2, 2, 1)
    assert p.rsample(torch.Size([3])).shape == (3, 2, 2, 1)
    assert p.distribution.covariance_matrix.shape == (2, 2, 2)
    assert (p.distribution.covariance_matrix[..., 0, 1].abs() > 0).all()
    scalar_acq = LogExpectedImprovement(model, best_f=Y.max())
    bounds = X.new_tensor([[1.01], [1.5]])
    for acq, q in (
        (scalar_acq, 1),
        (
            qLogExpectedImprovement(
                model, best_f=Y.max(), sampler=SobolQMCNormalSampler(torch.Size([16]), seed=74)
            ),
            2,
        ),
        (qPosteriorVariance(model), 2),
    ):
        candidate, value = optimize_acqf(
            acq, bounds, q=q, num_restarts=2, raw_samples=8, options={"maxiter": 10}
        )
        assert candidate.shape == (q, 1)
        assert torch.isfinite(value).all()
        assert (candidate >= bounds[0]).all() and (candidate <= bounds[1]).all()


def test_fixed_noise_and_posterior_noise_contract():
    X = torch.linspace(0, 1, 6, dtype=torch.double)[:, None]
    Y = X.cos()
    noise = torch.linspace(0.01, 0.03, len(X), dtype=X.dtype)[:, None]
    model = StateSpaceMaternGP(X, Y, train_Yvar=noise)
    query = X.new_tensor([[0.3], [1.1]])
    latent = model.posterior(query)
    with pytest.raises(ValueError, match="explicit prediction noise"):
        model.posterior(query, observation_noise=True)
    prediction_noise = query.new_full(query.shape, 0.2)
    observed = model.posterior(query, observation_noise=prediction_noise)
    torch.testing.assert_close(observed.variance - latent.variance, prediction_noise)
    assert model.log_noise is None
