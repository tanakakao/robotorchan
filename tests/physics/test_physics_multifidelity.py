import pytest
import torch

from robotorchan.models import MixedSingleTaskMultiFidelityGP, SingleTaskMultiFidelityGP
from robotorchan.physics import PhysicsMean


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
    x = torch.tensor(
        [[0.1, 0.0, 0.2], [0.5, 1.0, 0.5], [0.9, 0.0, 1.0]], dtype=torch.double
    )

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
