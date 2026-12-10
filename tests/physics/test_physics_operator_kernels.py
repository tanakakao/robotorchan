"""Green covariance and exact differential identities."""

import pytest
import torch
from gpytorch.kernels import RBFKernel
from gpytorch.means import ZeroMean

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    CurlFreeRBFKernel,
    DivergenceFreeRBFKernel,
    GreenFunctionKernel,
    dirichlet_poisson_green_1d,
)


def test_green_quadrature_psd_and_boundary():
    x = torch.linspace(0, 1, 7, dtype=torch.double).unsqueeze(-1).requires_grad_()
    nodes = torch.linspace(0.05, 0.95, 10, dtype=x.dtype).unsqueeze(-1)
    weights = x.new_full((10,), 0.1)
    base = RBFKernel().double()
    kernel = GreenFunctionKernel(base, dirichlet_poisson_green_1d, nodes, weights)
    a = dirichlet_poisson_green_1d(x, nodes) * weights
    expected = a @ base(nodes).to_dense() @ a.T
    actual = kernel(x).to_dense()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kernel(x, diag=True), actual.diagonal())
    torch.testing.assert_close(actual[[0, -1]], torch.zeros_like(actual[[0, -1]]))
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    assert torch.isfinite(torch.autograd.grad(actual.sum(), x)[0]).all()
    model = SingleTaskGP(
        x[1:-1].detach(),
        (x[1:-1] * (1 - x[1:-1])).detach(),
        covar_module=kernel,
        mean_module=ZeroMean(),
        outcome_transform=None,
    )
    mean = model.posterior(x[[0, -1]].detach()).mean
    torch.testing.assert_close(mean, torch.zeros_like(mean))


@pytest.mark.parametrize("cls", [CurlFreeRBFKernel, DivergenceFreeRBFKernel])
def test_vector_covariance_psd_cross_and_diag(cls):
    x = torch.tensor([[0.1, 0.2, 0], [0.1, 0.2, 1], [0.6, 0.8, 0]], dtype=torch.double)
    kernel = cls(spatial_dim=2).double()
    matrix = kernel(x).to_dense()
    torch.testing.assert_close(matrix, matrix.T)
    torch.testing.assert_close(kernel(x, diag=True), torch.ones(3, dtype=x.dtype))
    torch.testing.assert_close(kernel(x[:2], x[1:]).to_dense(), matrix[:2, 1:])
    assert torch.linalg.eigvalsh(matrix).min() >= -1e-10
    batched = x.unsqueeze(0).expand(2, -1, -1)
    torch.testing.assert_close(kernel(batched).to_dense(), matrix.expand(2, -1, -1))


@pytest.mark.parametrize("cls", [CurlFreeRBFKernel, DivergenceFreeRBFKernel])
def test_differential_constraint(cls):
    u = torch.tensor([0.2, 0.4], dtype=torch.double, requires_grad=True)
    v = u.new_tensor([[0.6, 0.7, 0]])
    ids = u.new_tensor([[0], [1]])
    query = torch.cat([u.expand(2, -1), ids], dim=-1)
    kernel = cls(spatial_dim=2).double()
    values = kernel(query, v).to_dense().squeeze(-1)
    grads = torch.stack([torch.autograd.grad(value, u, retain_graph=True)[0] for value in values])
    residual = grads.trace() if cls is DivergenceFreeRBFKernel else grads[1, 0] - grads[0, 1]
    torch.testing.assert_close(residual, u.new_zeros(()), atol=1e-10, rtol=0)


def test_vector_gp_fit_and_posterior():
    x = torch.tensor([[0.1, 0.2, 0], [0.1, 0.2, 1], [0.6, 0.8, 0]], dtype=torch.double)
    y = x.new_tensor([[0.2], [-0.1], [0.8]])
    model = SingleTaskGP(
        x,
        y,
        covar_module=DivergenceFreeRBFKernel(spatial_dim=2),
        mean_module=ZeroMean(),
        outcome_transform=None,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    query = x.clone().requires_grad_()
    posterior = model.posterior(query)
    assert torch.isfinite(posterior.variance).all()
    assert torch.isfinite(torch.autograd.grad(posterior.mean.sum(), query)[0]).all()
