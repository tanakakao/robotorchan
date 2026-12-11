"""Mixed second derivatives and fixed inducing-point variational inference."""

import pytest
import torch
from gpytorch.kernels import ScaleKernel

from robotorchan.models import SingleTaskGP, SingleTaskVariationalGP
from robotorchan.physics import (
    AffinePhysicsCoordinates,
    DerivativeConstantMean,
    DerivativeObservationKernel,
    DifferentialPhysicsMean,
    DirectionalDerivativeRBFKernel,
    derivative_inputs,
    differential_inputs,
    extend_differential_inputs,
    mixed_derivative_inputs,
)


@pytest.mark.parametrize("p", [0, 1, 2])
@pytest.mark.parametrize("q", [0, 1, 2])
def test_mixed_covariance_against_autograd(p, q):
    u = torch.tensor([[0.2, 0.4]], dtype=torch.double, requires_grad=True)
    v = torch.tensor([[0.6, 0.7]], dtype=torch.double, requires_grad=True)
    a, c = u.new_tensor([0.3, 0.8]), u.new_tensor([0.1, -0.6])
    b, d = u.new_tensor([-0.5, 0.2]), u.new_tensor([0.7, 0.4])
    kernel = DirectionalDerivativeRBFKernel(2).double()
    kernel.base_kernel.lengthscale = u.new_tensor([0.4, 0.7])
    length = kernel.base_kernel.lengthscale
    expected = torch.exp(-0.5 * ((u - v) / length).square().sum())
    for direction in (a, c)[:p]:
        expected = (torch.autograd.grad(expected, u, create_graph=True)[0] * direction).sum()
    for direction in (b, d)[:q]:
        expected = (torch.autograd.grad(expected, v, create_graph=True)[0] * direction).sum()
    x = mixed_derivative_inputs(u, a, c) if p == 2 else differential_inputs(u, p, a if p else None)
    y = mixed_derivative_inputs(v, b, d) if q == 2 else differential_inputs(v, q, b if q else None)
    if x.shape[-1] != y.shape[-1]:
        if p != 2:
            x = extend_differential_inputs(x, 2)
        if q != 2:
            y = extend_differential_inputs(y, 2)
    torch.testing.assert_close(kernel(x, y).to_dense().squeeze(), expected)
    torch.testing.assert_close(kernel(x, y, diag=True).squeeze(), expected)


def test_mixed_psd_mean_and_coordinate_scaling():
    x = torch.tensor([[0.2, 0.4], [0.6, 0.8]], dtype=torch.double)
    a, b = x.new_tensor([1.0, 0.0]), x.new_tensor([0.0, 1.0])
    coords = AffinePhysicsCoordinates(input_scale=x.new_tensor([2.0, 4.0]))
    value = extend_differential_inputs(differential_inputs(x, 0), 2)
    partial = extend_differential_inputs(differential_inputs(x, 1, a), 2)
    mixed = mixed_derivative_inputs(x, a, b)
    q = torch.cat([value, partial, mixed])
    kernel = DirectionalDerivativeRBFKernel(2, coordinates=coords).double()
    actual = kernel(q).to_dense()
    torch.testing.assert_close(actual, actual.T)
    torch.testing.assert_close(kernel(q, diag=True), actual.diagonal())
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    ref = DirectionalDerivativeRBFKernel(2).double()
    scaled = mixed_derivative_inputs(x, a / 2, b / 4)
    torch.testing.assert_close(kernel(mixed).to_dense(), ref(scaled).to_dense())
    mean = DifferentialPhysicsMean(
        lambda u: u[..., 0] * u[..., 1], spatial_dim=2, directional=True, coordinates=coords
    )
    torch.testing.assert_close(mean(mixed), x.new_ones(2))
    with pytest.raises(ValueError, match="second direction"):
        kernel(mixed.clone().index_fill(-1, torch.tensor([5, 6]), 0)).to_dense()


def test_independent_mixed_observation_exact_gp():
    x = torch.tensor([[0.1, 0.2], [0.5, 0.4], [0.8, 0.9]], dtype=torch.double)
    a, b = x.new_tensor([1.0, 0.0]), x.new_tensor([0.0, 1.0])
    value = extend_differential_inputs(differential_inputs(x, 0), 2)
    mixed = mixed_derivative_inputs(x[1:2], a, b)
    q = torch.cat([value, mixed])
    y = torch.cat([(x[:, 0] * x[:, 1]).unsqueeze(-1), x.new_ones((1, 1))])
    model = SingleTaskGP(
        q,
        y,
        train_Yvar=torch.full_like(y, 1e-4),
        covar_module=ScaleKernel(DirectionalDerivativeRBFKernel(2)),
        mean_module=DifferentialPhysicsMean(
            lambda u: 0.5 * u[..., 0] * u[..., 1], spatial_dim=2, directional=True
        ),
        outcome_transform=None,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    query = x[:2].clone().requires_grad_()
    query_value = extend_differential_inputs(differential_inputs(query, 0), 2)
    value = model.posterior(query_value).mean
    grad = torch.autograd.grad(value.sum(), query, create_graph=True)[0]
    cross = torch.autograd.grad(grad[:, 0].sum(), query)[0][:, 1]
    direct = model.posterior(mixed_derivative_inputs(query.detach(), a, b)).mean
    torch.testing.assert_close(cross, direct.squeeze(-1), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("directional", [False, True])
def test_fixed_value_inducing_variational_gp(directional):
    torch.manual_seed(7)
    x = torch.linspace(0.1, 0.9, 8, dtype=torch.double).unsqueeze(-1)
    a = x.new_ones(1)
    if directional:
        value = differential_inputs(x, 0)
        partial = differential_inputs(x[::2], 1, a)
        kernel = DirectionalDerivativeRBFKernel(1)
        mean = DifferentialPhysicsMean(lambda u: u[..., 0], spatial_dim=1, directional=True)
    else:
        value = derivative_inputs(x)
        partial = derivative_inputs(x[::2], 1)
        kernel = DerivativeObservationKernel(1)
        mean = DerivativeConstantMean()
    train_x = torch.cat([value, partial])
    y = torch.cat([x.sin(), x[::2].cos()])
    inducing = value[::2].clone()
    model = SingleTaskVariationalGP(
        train_x,
        y,
        covar_module=ScaleKernel(kernel),
        mean_module=mean,
        inducing_points=inducing,
        learn_inducing_points=False,
        outcome_transform=None,
    )
    model.fit(epochs=5, batch_size=4)
    actual = model.model.variational_strategy.inducing_points
    torch.testing.assert_close(actual, inducing)
    assert not actual.requires_grad
    posterior = model.posterior(value)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    assert torch.isfinite(model.posterior(partial).mean).all()
