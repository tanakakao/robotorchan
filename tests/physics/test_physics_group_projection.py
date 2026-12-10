"""Finite group projection and integration with native GP wrappers."""

import pytest
import torch
from gpytorch.kernels import RBFKernel
from gpytorch.means import ZeroMean

from robotorchan.models import SingleTaskGP, SingleTaskVariationalGP
from robotorchan.physics import (
    AffinePhysicsCoordinates,
    FiniteGroupEquivariantKernel,
    FiniteGroupInvariantKernel,
    PhysicalAnisotropicKernel,
    RadialInvariantKernel,
    make_physics_transforms,
)


def _group(x):
    eye = torch.eye(2, dtype=x.dtype, device=x.device)
    rotation = x.new_tensor([[0, -1], [1, 0]])
    return torch.stack([eye, rotation, -eye, -rotation])


def _components(x):
    ids = x.new_tensor([0, 1]).expand(x.shape[0], 2).reshape(-1, 1)
    return torch.cat([x.repeat_interleave(2, dim=0), ids], dim=-1)


def test_finite_equivariance_both_arguments_and_nonradial():
    x = torch.tensor([[0.2, 0.3], [0.6, 0.8]], dtype=torch.double)
    group = _group(x)
    q = _components(x).requires_grad_()
    rotated = _components(x @ group[1].T)
    kernel = FiniteGroupEquivariantKernel(RBFKernel(ard_num_dims=2), group).double()
    kernel.base_kernel.lengthscale = x.new_tensor([0.3, 0.7])
    matrix = kernel(q).to_dense()
    transform = torch.kron(torch.eye(len(x), dtype=x.dtype), group[1])
    torch.testing.assert_close(kernel(rotated, q).to_dense(), transform @ matrix)
    torch.testing.assert_close(kernel(q, rotated).to_dense(), matrix @ transform.T)
    torch.testing.assert_close(kernel(q, diag=True), matrix.diagonal())
    assert torch.linalg.eigvalsh(matrix).min() >= -1e-10
    assert torch.isfinite(torch.autograd.grad(matrix.sum(), q)[0]).all()
    # Variance transverse to the radius is nonzero, unlike radial equivariance.
    transverse = x.new_tensor([-0.3, 0.2])
    assert transverse @ matrix[:2, :2] @ transverse > 1e-6
    batched = q.detach().unsqueeze(0).expand(2, -1, -1)
    torch.testing.assert_close(kernel(batched, q).to_dense(), matrix.expand(2, -1, -1))


def test_trivial_output_representation_and_invalid_representation():
    x = torch.tensor([[0.2, 0.3], [0.6, 0.8]], dtype=torch.double)
    group = _group(x)
    rep = x.new_ones((4, 1, 1))
    augmented = torch.cat([x, x.new_zeros((2, 1))], dim=-1)
    scalar = FiniteGroupInvariantKernel(RBFKernel(), group).double()
    vector = FiniteGroupEquivariantKernel(RBFKernel(), group, representation=rep).double()
    torch.testing.assert_close(vector(augmented).to_dense(), scalar(x).to_dense())
    rep[1] = -1
    with pytest.raises(ValueError, match="multiplication"):
        FiniteGroupEquivariantKernel(RBFKernel(), group, representation=rep)


def test_finite_equivariant_gp_fit_and_state_dict():
    x = torch.tensor([[0.2, 0.3], [0.6, 0.8]], dtype=torch.double)
    group = _group(x)
    q = _components(x)
    y = x[:, [1, 0]].clone()
    y[:, 0] *= -1
    kernel = FiniteGroupEquivariantKernel(RBFKernel(), group)
    model = SingleTaskGP(
        q,
        y.reshape(-1, 1),
        covar_module=kernel,
        mean_module=ZeroMean(),
        outcome_transform=None,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    rotated = _components(x @ group[1].T)
    transform = torch.kron(torch.eye(len(x), dtype=x.dtype), group[1])
    mean = model.posterior(q).mean
    torch.testing.assert_close(model.posterior(rotated).mean, transform @ mean)
    restored = FiniteGroupEquivariantKernel(RBFKernel(), group).double()
    restored.load_state_dict(kernel.state_dict())
    torch.testing.assert_close(restored(q).to_dense(), kernel(q).to_dense())


def test_physics_kernel_variational_with_matched_coordinates():
    x = torch.linspace(2, 6, 8, dtype=torch.double).unsqueeze(-1)
    y = x.square()
    coords, it, ot = make_physics_transforms(x, y)
    kernel = RadialInvariantKernel(RBFKernel(), coordinates=coords)
    model = SingleTaskVariationalGP(
        x,
        y,
        covar_module=kernel,
        input_transform=it,
        outcome_transform=ot,
        inducing_points=4,
    )
    model.fit(epochs=3, batch_size=4)
    query = x[:2].clone().requires_grad_()
    posterior = model.posterior(query)
    assert torch.isfinite(posterior.variance).all()
    assert torch.isfinite(torch.autograd.grad(posterior.mean.sum(), query)[0]).all()


def test_anisotropic_state_and_physical_coordinate_mapping():
    x = torch.tensor([[0.2, 0.3], [0.6, 0.8]], dtype=torch.double)

    def factor(u):
        return torch.diag_embed(0.3 + u)

    coords = AffinePhysicsCoordinates(input_offset=1.0, input_scale=2.0)
    original = PhysicalAnisotropicKernel(factor, coordinates=coords).double()
    clone = PhysicalAnisotropicKernel(factor).double()
    clone.load_state_dict(original.state_dict())
    expected = PhysicalAnisotropicKernel(factor)(1 + 2 * x).to_dense()
    torch.testing.assert_close(original(x).to_dense(), expected)
    torch.testing.assert_close(clone(x).to_dense(), expected)
