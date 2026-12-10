"""Continuous orthogonal symmetry and anisotropic covariance contracts."""

import pytest
import torch
from gpytorch.kernels import RBFKernel

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    PhysicalAnisotropicKernel,
    PhysicalGibbsKernel,
    RadialEquivariantKernel,
    RadialInvariantKernel,
)


def test_radial_invariance_under_arbitrary_rotation():
    x = torch.tensor([[0.2, 0.4], [0.7, 0.3]], dtype=torch.double)
    angle = x.new_tensor(0.37)
    c, s = angle.cos(), angle.sin()
    rotation = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
    kernel = RadialInvariantKernel(RBFKernel()).double()
    torch.testing.assert_close(kernel(x @ rotation.T, x).to_dense(), kernel(x).to_dense())


def _components(x):
    indices = torch.arange(x.shape[-1], dtype=x.dtype, device=x.device)
    points = x.unsqueeze(-2).expand(*x.shape[:-1], x.shape[-1], x.shape[-1])
    ids = indices.expand(*x.shape[:-1], x.shape[-1]).unsqueeze(-1)
    return torch.cat([points, ids], dim=-1).flatten(-3, -2)


def test_vector_equivariance_and_native_gp():
    x = torch.tensor([[0.2, 0.4], [0.7, 0.3]], dtype=torch.double)
    rotation = x.new_tensor([[0.6, -0.8], [0.8, 0.6]])
    kernel = RadialEquivariantKernel(RBFKernel(), spatial_dim=2).double()
    inputs = _components(x)
    rotated = _components(x @ rotation.T)
    matrix = kernel(inputs).to_dense()
    transform = torch.kron(torch.eye(2, dtype=x.dtype), rotation)
    torch.testing.assert_close(kernel(rotated, inputs).to_dense(), transform @ matrix)
    torch.testing.assert_close(kernel(inputs, diag=True), matrix.diagonal())
    assert torch.linalg.eigvalsh(matrix).min() >= -1e-10
    model = SingleTaskGP(inputs, x.reshape(-1, 1), covar_module=kernel, outcome_transform=None)
    model.eval()
    # Zero or equivariant mean is necessary; set the native constant to zero.
    model.mean_module.constant = 0.0
    mean = model.posterior(inputs).mean
    torch.testing.assert_close(model.posterior(rotated).mean, transform @ mean)
    with pytest.raises(ValueError, match="component"):
        kernel(inputs + inputs.new_tensor([0, 0, 0.5])).to_dense()


def test_anisotropic_matches_gibbs_and_ard_rbf():
    x = torch.tensor([[0.2, 0.4], [0.5, 0.7], [0.9, 0.1]], dtype=torch.double)
    isotropic = PhysicalAnisotropicKernel(
        lambda u: torch.diag_embed((0.2 + u[..., :1]).expand_as(u))
    )
    gibbs = PhysicalGibbsKernel(lambda u: 0.2 + u[..., 0])
    torch.testing.assert_close(isotropic(x).to_dense(), gibbs(x).to_dense())
    scales = x.new_tensor([0.3, 0.8])
    kernel = PhysicalAnisotropicKernel(lambda u: torch.diag_embed(scales.expand_as(u)))
    base = RBFKernel(ard_num_dims=2).double()
    base.lengthscale = scales
    torch.testing.assert_close(kernel(x).to_dense(), base(x).to_dense())


def test_nonstationary_matrix_scale_batched_cross_and_gradients():
    x = torch.tensor([[0.2, 0.4], [0.5, 0.7], [0.9, 0.1]], dtype=torch.double)

    def factor(u):
        a = 0.2 + u[..., 0]
        b = 0.3 + u[..., 1]
        row1 = torch.stack([a, torch.zeros_like(a)], dim=-1)
        row2 = torch.stack([0.1 * a, b], dim=-1)
        return torch.stack([row1, row2], dim=-2)

    x = x.unsqueeze(0).repeat(2, 1, 1).requires_grad_()
    kernel = PhysicalAnisotropicKernel(factor)
    actual = kernel(x).to_dense()
    torch.testing.assert_close(actual, actual.transpose(-1, -2))
    torch.testing.assert_close(kernel(x, diag=True), actual.diagonal(dim1=-2, dim2=-1))
    torch.testing.assert_close(kernel(x, x[0, :2]).to_dense(), actual[..., :2])
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    assert torch.isfinite(torch.autograd.grad(actual.sum(), x)[0]).all()
    with pytest.raises(ValueError, match="positive diagonal"):
        PhysicalAnisotropicKernel(lambda u: -factor(u))(x).to_dense()
