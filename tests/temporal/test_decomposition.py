"""Additive conditional moments and native posterior reconstruction."""

import pytest
import torch
from botorch.models.transforms.input import Normalize

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal import additive_component_posterior, make_temporal_kernel


@pytest.mark.parametrize("fixed_noise", [False, True])
@pytest.mark.parametrize("standardize", [False, True])
def test_reconstruction(fixed_noise, standardize):
    t = torch.tensor([0.0, 0.13, 0.41, 0.72, 1.0], dtype=torch.double)[:, None]
    y = 4 + 2 * torch.sin(6 * t)
    kernel = make_temporal_kernel("rbf") + make_temporal_kernel("periodic", period_length=1.0)
    kwargs = {} if standardize else {"outcome_transform": None}
    model = SingleTaskGP(
        t,
        y,
        train_Yvar=torch.full_like(y, 0.03) if fixed_noise else None,
        covar_module=kernel.double(),
        **kwargs,
    )
    model.eval()
    test = torch.tensor([[0.2], [0.8], [1.3]], dtype=t.dtype)
    p = additive_component_posterior(model, test)
    native = model.posterior(test)
    torch.testing.assert_close(p.total_mean, native.mean.squeeze(-1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        p.total_covariance, native.mvn.covariance_matrix, atol=1e-6, rtol=1e-6
    )
    assert p.mean.shape == (2, 3)
    assert p.variance.shape == (2, 3)
    assert p.covariance[0, :, 1, :].abs().max() > 0
    assert p.rsample(torch.Size([5])).shape == (5, 2, 3)


def test_confounded_components_and_joint_sampling():
    torch.manual_seed(7)
    x = torch.tensor([[0.0], [0.4], [1.0]], dtype=torch.double)
    k1 = make_temporal_kernel("rbf").double()
    k2 = make_temporal_kernel("rbf").double()
    model = SingleTaskGP(x, x.sin(), covar_module=k1 + k2, outcome_transform=None)
    model.eval()
    p = additive_component_posterior(model, x)
    torch.testing.assert_close(p.mean[0], p.mean[1])
    assert (p.covariance[0, :, 1, :].diagonal() < 0).all()
    draws = p.rsample(torch.Size([12000])).detach().flatten(start_dim=1)
    torch.testing.assert_close(draws.mean(dim=0), p.mean.detach().flatten(), atol=0.025, rtol=0)
    torch.testing.assert_close(
        torch.cov(draws.T), p.covariance.detach().reshape(6, 6), atol=0.025, rtol=0.08
    )
    independent_variance = p.variance.sum(dim=0)
    assert (independent_variance > p.total_covariance.diagonal()).all()


def test_fitted_model_and_candidate_gradient():
    x = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    y = torch.sin(6 * x) + x
    kernel = make_temporal_kernel("linear") + make_temporal_kernel("periodic")
    model = SingleTaskGP(x, y, covar_module=kernel.double())
    model.fit(optimizer_kwargs={"options": {"maxiter": 25}})
    model.eval()
    test = torch.tensor([[0.25], [1.2]], dtype=x.dtype, requires_grad=True)
    p = additive_component_posterior(model, test)
    torch.testing.assert_close(p.total_mean, model.posterior(test).mean.squeeze(-1))
    gradient = torch.autograd.grad(p.total_mean.sum(), test)[0]
    assert torch.isfinite(gradient).all()


def test_unsupported_model_contract():
    x = torch.linspace(0, 1, 5, dtype=torch.double)[:, None]
    kernel = make_temporal_kernel("rbf").double()
    model = SingleTaskGP(x, x, covar_module=kernel)
    model.eval()
    with pytest.raises(ValueError, match="AdditiveKernel"):
        additive_component_posterior(model, x)
    model = SingleTaskGP(
        x,
        x,
        covar_module=kernel + make_temporal_kernel("linear").double(),
        input_transform=Normalize(d=1),
    )
    model.eval()
    with pytest.raises(ValueError, match="input transforms"):
        additive_component_posterior(model, x)
