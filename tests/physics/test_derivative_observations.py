"""Native derivative covariance selection and mixed observation GP tests."""

import pytest
import torch
from gpytorch.kernels import ScaleKernel

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    AffinePhysicsCoordinates,
    DerivativeConstantMean,
    DerivativeObservationKernel,
    derivative_inputs,
    derivative_targets,
)


def test_rbf_selected_analytic_covariance():
    x = torch.tensor([[0.2], [0.7]], dtype=torch.double)
    kinds = torch.tensor([0, 1])
    q = derivative_inputs(x, kinds)
    kernel = DerivativeObservationKernel(1).double()
    kernel.base_kernel.lengthscale = 0.4
    length = kernel.base_kernel.lengthscale.squeeze()
    delta = x[0, 0] - x[1, 0]
    k = torch.exp(-0.5 * (delta / length).square())
    actual = kernel(q).to_dense()
    expected = torch.stack(
        [
            torch.stack([k.new_ones(()), k * delta / length.square()]),
            torch.stack([k * delta / length.square(), length.reciprocal().square()]),
        ]
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kernel(q, diag=True), actual.diagonal())
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10


@pytest.mark.parametrize("kind", ["rbf", "matern52"])
def test_native_selection_batches_cross_and_gradients(kind):
    x = torch.tensor([[0.2, 0.4], [0.6, 0.8], [0.9, 0.3]], dtype=torch.double)
    q = derivative_inputs(x, torch.tensor([0, 2, 1])).requires_grad_()
    kernel = DerivativeObservationKernel(2, kind=kind).double()
    actual = kernel(q).to_dense()
    native = kernel.base_kernel(x).to_dense()
    indices = torch.tensor([0, 5, 7])
    torch.testing.assert_close(actual, native[indices][:, indices])
    torch.testing.assert_close(kernel(q[:2], q[1:]).to_dense(), actual[:2, 1:])
    batched = q.unsqueeze(0).expand(2, -1, -1)
    torch.testing.assert_close(kernel(batched).to_dense(), actual.expand(2, -1, -1))
    assert torch.linalg.eigvalsh(actual).min() >= -1e-10
    grad = torch.autograd.grad(kernel(q[:1], q[1:]).to_dense().sum(), q)[0]
    assert torch.isfinite(grad).all()


def test_chain_rule_targets_and_covariance():
    coords = AffinePhysicsCoordinates(input_scale=2.0, output_offset=10.0, output_scale=4.0)
    x = torch.tensor([[0.2], [0.7]], dtype=torch.double)
    kind = torch.tensor([0, 1])
    q = derivative_inputs(x, kind)
    kernel = DerivativeObservationKernel(1, coordinates=coords).double()
    native = kernel.base_kernel(x).to_dense()
    ids = torch.tensor([0, 3])
    scale = x.new_tensor([1.0, 0.5])
    expected = native[ids][:, ids] * scale[:, None] * scale[None, :]
    torch.testing.assert_close(kernel(q).to_dense(), expected)
    y = x.new_tensor([[14.0], [8.0]])
    targets, noise = derivative_targets(y, kind, coords, torch.ones_like(y))
    torch.testing.assert_close(targets, x.new_tensor([[1.0], [2.0]]))
    torch.testing.assert_close(noise, torch.full_like(y, 1 / 16))
    with pytest.raises(ValueError, match="integer"):
        derivative_inputs(x, 0.5)


def test_partial_derivative_gp_fit_and_value_gradient():
    x = torch.tensor([[0.1], [0.5], [0.9]], dtype=torch.double)
    q = torch.cat([derivative_inputs(x), derivative_inputs(x[1:2], 1)])
    y = torch.cat([x.sin(), x[1:2].cos()])
    model = SingleTaskGP(
        q,
        y,
        train_Yvar=torch.full_like(y, 1e-4),
        covar_module=ScaleKernel(DerivativeObservationKernel(1)),
        mean_module=DerivativeConstantMean(),
        outcome_transform=None,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 10}})
    query = x[:2].clone().requires_grad_()
    value = model.posterior(derivative_inputs(query)).mean
    grad = torch.autograd.grad(value.sum(), query)[0]
    partial = model.posterior(derivative_inputs(query.detach(), 1)).mean
    torch.testing.assert_close(grad, partial, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(model.posterior(derivative_inputs(query, 1)).variance).all()
