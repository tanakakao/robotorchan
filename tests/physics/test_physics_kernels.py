"""Physical pullback, group projection and nonstationary covariance tests."""

import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from gpytorch.kernels import RBFKernel

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    AffinePhysicsCoordinates,
    DimensionlessFeatures,
    FiniteGroupInvariantKernel,
    PhysicalFeatureKernel,
    PhysicalGibbsKernel,
)


def test_feature_pullback_and_gradient():
    x = torch.tensor([[0.2, 0.3], [0.5, 0.7]], dtype=torch.double, requires_grad=True)
    coords = AffinePhysicsCoordinates(input_offset=1.0, input_scale=2.0)
    feature = DimensionlessFeatures(x.new_tensor([1.0, 1.0]), x.new_tensor([[1.0, -1.0]]))
    base = RBFKernel().double()
    kernel = PhysicalFeatureKernel(base, feature, coordinates=coords)
    z = feature(1 + 2 * x)
    actual = kernel(x).to_dense()
    torch.testing.assert_close(actual, base(z).to_dense())
    torch.testing.assert_close(kernel(x, diag=True), actual.diagonal())
    assert torch.isfinite(torch.autograd.grad(actual.sum(), x)[0]).all()


def test_group_projection_invariance_psd_and_gradient():
    x = torch.tensor([[0.2, 0.4], [0.6, 0.9], [0.1, 0.8]], dtype=torch.double)
    eye = torch.eye(2, dtype=x.dtype)
    swap = eye.flip(0)
    kernel = FiniteGroupInvariantKernel(RBFKernel(ard_num_dims=2), torch.stack([eye, swap]))
    kernel = kernel.double()
    kernel.base_kernel.lengthscale = x.new_tensor([0.3, 0.8])
    x.requires_grad_()
    actual = kernel(x).to_dense()
    torch.testing.assert_close(kernel(x @ swap, x).to_dense(), actual)
    torch.testing.assert_close(kernel(x, x @ swap).to_dense(), actual)
    torch.testing.assert_close(kernel(x, diag=True), actual.diagonal())
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    assert torch.isfinite(torch.autograd.grad(actual.sum(), x)[0]).all()
    with pytest.raises(ValueError, match="distinct"):
        FiniteGroupInvariantKernel(RBFKernel(), torch.stack([eye, eye]))


def test_gibbs_constant_limit_and_nonstationary_psd():
    x = torch.linspace(0.1, 0.9, 6, dtype=torch.double).unsqueeze(-1)
    base = RBFKernel().double()
    base.lengthscale = 0.4
    constant = PhysicalGibbsKernel(lambda u: torch.full_like(u[..., 0], 0.4))
    torch.testing.assert_close(constant(x).to_dense(), base(x).to_dense())
    x.requires_grad_()
    kernel = PhysicalGibbsKernel(lambda u: 0.1 + u[..., 0])
    actual = kernel(x).to_dense()
    torch.testing.assert_close(actual, actual.T)
    torch.testing.assert_close(kernel(x, diag=True), torch.ones_like(x[:, 0]))
    torch.testing.assert_close(kernel(x[:2], x[2:]).to_dense(), actual[:2, 2:])
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    assert torch.isfinite(torch.autograd.grad(actual.sum(), x)[0]).all()


def test_invariant_gp_posterior_and_acquisition():
    x = torch.tensor([[0.1], [0.4], [0.8]], dtype=torch.double)
    matrices = x.new_tensor([[[1.0]], [[-1.0]]])
    model = SingleTaskGP(
        x,
        x.square(),
        covar_module=FiniteGroupInvariantKernel(RBFKernel(), matrices),
        outcome_transform=None,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    q = x[:2].unsqueeze(0).clone().requires_grad_()
    torch.testing.assert_close(model.posterior(q).mean, model.posterior(-q).mean)
    acq = qLogExpectedImprovement(model=model, best_f=x.square().max())
    assert torch.isfinite(torch.autograd.grad(acq(q).sum(), q)[0]).all()
