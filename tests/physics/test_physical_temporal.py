import pytest
import torch

from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicalParameter, PhysicsMean, physical_rollout
from robotorchan.temporal import joint_forecast


def test_time_dependent_physical_rollout():
    times = torch.tensor([0.0, 0.1, 0.4, 0.8, 1.0], dtype=torch.double)
    rate = times.new_tensor(2.0).requires_grad_()
    initial = times.new_tensor([1.0]).requires_grad_()
    path = physical_rollout(
        lambda t, x: rate * t.expand_as(x), initial, times, max_step=0.05
    )
    torch.testing.assert_close(path[:, 0], 1 + times.square())
    gradient = torch.autograd.grad(path[-1].sum(), (rate, initial))
    torch.testing.assert_close(gradient[0], times.new_tensor(0.5))
    torch.testing.assert_close(gradient[1], times.new_ones(1))
    with pytest.raises(ValueError, match="RHS"):
        physical_rollout(lambda t, x: x.sum(), initial, times)


def test_physics_mean_native_joint_forecast():
    x = torch.linspace(0, 0.6, 8, dtype=torch.double).unsqueeze(-1)
    rate = PhysicalParameter(x.new_tensor(0.7), trainable=True)

    class Decay(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rate = rate

        def forward(self, inputs):
            return torch.exp(-self.rate() * inputs[..., 0])

    law = Decay()
    y = torch.exp(-0.8 * x) + 0.02 * torch.sin(5 * x)
    model = SingleTaskGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.001),
        mean_module=PhysicsMean(law),
        outcome_transform=None,
    )
    model.train()
    loss = -model.make_mll()(model(x), y.squeeze(-1))
    loss.backward()
    assert rate.raw_value.grad is not None
    assert torch.isfinite(rate.raw_value.grad)
    model.eval()
    future = x.new_tensor([[0.7], [0.85], [1.0]])
    forecast = joint_forecast(model, future, num_samples=4)
    assert forecast.mean.shape == (3, 1)
    assert forecast.samples.shape == (4, 3, 1)
    assert (forecast.variance > 0).all()
    assert torch.isfinite(forecast.samples).all()
