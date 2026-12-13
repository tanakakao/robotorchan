import pytest
import torch
from gpytorch.kernels import RBFKernel

from robotorchan.models import (
    MixedSingleTaskMultiFidelityGP,
    SingleTaskGP,
    SingleTaskMultiFidelityGP,
)
from robotorchan.physics import (
    AutoregressiveFidelityLoading,
    FidelityBias,
    PhysicalParameter,
    PhysicsMean,
    autoregressive_fidelity_kernel,
)


@pytest.mark.parametrize("linear_truncated", [True, False])
def test_multifidelity_physics_mean(linear_truncated):
    x = torch.tensor([[0.1, 0.2], [0.5, 0.5], [0.9, 1.0]], dtype=torch.double)

    def physical(inputs):
        return inputs[..., 0] + 0.3 * (1 - inputs[..., 1])

    mean = PhysicsMean(physical)
    y = physical(x).unsqueeze(-1)
    model = SingleTaskMultiFidelityGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        data_fidelities=[1],
        linear_truncated=linear_truncated,
        mean_module=mean,
        outcome_transform=None,
    )
    assert model.mean_module is mean
    model.eval()
    query = x.new_tensor([[0.2, 1.0], [0.8, 0.4]]).requires_grad_()
    posterior = model.posterior(query)
    torch.testing.assert_close(posterior.mean.squeeze(-1), physical(query))
    assert torch.isfinite(posterior.variance).all()
    gradient = torch.autograd.grad(posterior.mean.sum(), query)[0]
    torch.testing.assert_close(gradient, x.new_tensor([[1.0, -0.3], [1.0, -0.3]]))


def test_mixed_multifidelity_physics_mean():
    x = torch.tensor([[0.1, 0.0, 0.2], [0.5, 1.0, 0.5], [0.9, 0.0, 1.0]], dtype=torch.double)

    def physical(inputs):
        return inputs[..., 0] + inputs[..., 1] * 0.2 + (1 - inputs[..., 2]) * 0.3

    mean = PhysicsMean(physical)
    y = physical(x).unsqueeze(-1)
    model = MixedSingleTaskMultiFidelityGP(
        x,
        y,
        cat_dims=[1],
        data_fidelities=[2],
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=mean,
        outcome_transform=None,
    )
    assert model.mean_module is mean
    model.eval()
    query = x.new_tensor([[0.2, 1.0, 1.0], [0.8, 0.0, 0.4]])
    torch.testing.assert_close(model.posterior(query).mean.squeeze(-1), physical(query))


def test_fidelity_bias_vanishes_at_target():
    x = torch.tensor([[0.2, 0.0], [0.2, 0.5], [0.2, 1.0]], dtype=torch.double)
    law = FidelityBias(
        lambda u: u[..., 0],
        lambda u: torch.ones_like(u[..., 0]) * 2,
        fidelity_dim=1,
        power=2,
    )
    torch.testing.assert_close(law(x), x.new_tensor([2.2, 0.7, 0.2]))


def test_autoregressive_fidelity_covariance():
    x = torch.tensor([[0.2, 0.0], [0.2, 1.0], [0.2, 2.0]], dtype=torch.double)
    kernels = [RBFKernel(active_dims=[0]) for _ in range(3)]
    kernel = autoregressive_fidelity_kernel(kernels, [2.0, -0.5], fidelity_dim=1).double()
    loading = x.new_tensor([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [-1.0, -0.5, 1.0]])
    expected = loading @ loading.mT
    actual = kernel(x).to_dense()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kernel(x, diag=True), expected.diagonal())
    assert torch.linalg.eigvalsh(actual).min() > 0
    batch = x.expand(2, -1, -1)
    torch.testing.assert_close(kernel(batch).to_dense(), expected.expand(2, -1, -1))


def test_fidelity_loading_rejects_fractional_levels():
    loading = AutoregressiveFidelityLoading(0, [1.0], fidelity_dim=-1)
    with pytest.raises(ValueError, match="integer fidelity"):
        loading(torch.tensor([[0.0, 0.5]]))


def test_trainable_transition_and_native_gp():
    x = torch.tensor([[0.1, 0.0], [0.5, 1.0], [0.9, 1.0]], dtype=torch.double)
    y = x[:, :1].square()
    transition = PhysicalParameter(x.new_tensor(0.8), trainable=True)
    kernel = autoregressive_fidelity_kernel(
        [RBFKernel(active_dims=[0]), RBFKernel(active_dims=[0])],
        [transition],
        fidelity_dim=1,
    )
    model = SingleTaskGP(
        x, y, train_Yvar=torch.full_like(y, 0.01), covar_module=kernel, outcome_transform=None
    )
    model.train()
    loss = -model.make_mll()(model(x), y.squeeze(-1))
    loss.backward()
    assert transition.raw_value.grad is not None
    assert torch.isfinite(transition.raw_value.grad)
    assert transition.raw_value.grad.abs() > 0
    model.eval()
    posterior = model.posterior(x.new_tensor([[0.3, 1.0]]))
    assert torch.isfinite(posterior.mean).all()
    assert (posterior.variance > 0).all()
