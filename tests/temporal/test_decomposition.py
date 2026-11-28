"""Additive conditional moments and native posterior reconstruction."""

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.models.transforms.input import Normalize
from botorch.optim import optimize_acqf
from gpytorch.kernels import RBFKernel, ScaleKernel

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


def test_exogenous_product_component_and_candidate():
    torch.manual_seed(4)
    t = torch.linspace(0, 1, 10, dtype=torch.double)
    u = torch.rand_like(t)
    x = torch.stack((t, u), dim=-1)
    y = (3 + torch.sin(6 * t) - (u - 0.6).square()).unsqueeze(-1)
    trend = make_temporal_kernel("linear")
    interaction = make_temporal_kernel("periodic") * ScaleKernel(RBFKernel(active_dims=(1,)))
    model = SingleTaskGP(x, y, covar_module=(trend + interaction).double())
    model.fit(optimizer_kwargs={"options": {"maxiter": 25}})
    model.eval()
    acq = LogExpectedImprovement(model, best_f=y.max())
    candidate, value = optimize_acqf(
        acq,
        bounds=x.new_tensor([[1.0, 0.0], [1.2, 1.0]]),
        q=1,
        num_restarts=2,
        raw_samples=16,
        fixed_features={0: 1.1},
    )
    assert torch.isfinite(value).all()
    torch.testing.assert_close(candidate[0, 0], x.new_tensor(1.1))
    p = additive_component_posterior(model, candidate)
    assert p.mean.shape == (2, 1)
    torch.testing.assert_close(p.total_mean, model.posterior(candidate).mean.squeeze(-1))


def test_original_units_and_repeated_coordinates():
    x = torch.linspace(0, 1, 6, dtype=torch.double)[:, None]
    y = 10 + 5 * torch.sin(6 * x)
    kernel = make_temporal_kernel("rbf") + make_temporal_kernel("periodic")
    model = SingleTaskGP(x, y, covar_module=kernel.double())
    model.eval()
    test = x[[2, 2, 4]]
    p = additive_component_posterior(model, test)
    z = additive_component_posterior(model, test, outcome_space="transformed")
    scale = model.outcome_transform.stdvs.reshape(())
    offset = model.outcome_transform.means.reshape(())
    torch.testing.assert_close(p.mean, z.mean * scale)
    torch.testing.assert_close(p.covariance, z.covariance * scale.square())
    torch.testing.assert_close(p.baseline, z.baseline * scale + offset)
    draws = p.rsample(torch.Size([10]))
    torch.testing.assert_close(draws[..., 0], draws[..., 1], atol=1e-6, rtol=1e-6)


def test_conditioning_uses_current_training_state():
    x = torch.linspace(0, 1, 6, dtype=torch.double)[:, None]
    y = torch.sin(6 * x)
    kernel = make_temporal_kernel("rbf") + make_temporal_kernel("linear")
    model = SingleTaskGP(x, y, covar_module=kernel.double(), outcome_transform=None)
    model.eval()
    new_x = x.new_tensor([[1.2]])
    model.posterior(new_x)
    updated = model.condition_on_observations(new_x, x.new_tensor([[0.7]]))
    updated.eval()
    p = additive_component_posterior(updated, new_x)
    native = updated.posterior(new_x)
    torch.testing.assert_close(p.total_mean, native.mean.squeeze(-1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        p.total_covariance, native.mvn.covariance_matrix, atol=1e-6, rtol=1e-6
    )
