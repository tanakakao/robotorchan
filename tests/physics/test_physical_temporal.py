import pytest
import torch

from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicalParameter, PhysicalTrajectory, PhysicsMean, physical_rollout
from robotorchan.temporal import joint_forecast


def test_time_dependent_physical_rollout():
    times = torch.tensor([0.0, 0.1, 0.4, 0.8, 1.0], dtype=torch.double)
    rate = times.new_tensor(2.0).requires_grad_()
    initial = times.new_tensor([1.0]).requires_grad_()
    path = physical_rollout(lambda t, x: rate * t.expand_as(x), initial, times, max_step=0.05)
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


def test_physical_trajectory_query_consistency_and_residual_gp():
    grid = torch.linspace(0, 1, 41, dtype=torch.double)

    class Dynamics(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rate = PhysicalParameter(grid.new_tensor(0.8), trainable=True)

        def forward(self, t, state):
            return -self.rate() * state

    rhs = Dynamics()
    law = PhysicalTrajectory(rhs, grid.new_ones(1), grid)
    query = grid.new_tensor([[0.0], [0.2], [0.575], [1.0]])
    expected = torch.exp(-0.8 * query[:, 0])
    torch.testing.assert_close(law(query), expected, atol=1e-8, rtol=1e-7)
    torch.testing.assert_close(law(query.flip(0)), law(query).flip(0))
    torch.testing.assert_close(law(query[2:3]), law(query)[2:3])
    torch.testing.assert_close(law(query.expand(2, -1, -1)), expected.expand(2, -1))
    grad = torch.autograd.grad(law(query).sum(), rhs.rate.raw_value)[0]
    torch.testing.assert_close(grad, (-query[:, 0] * expected).sum(), atol=1e-7, rtol=1e-6)
    with pytest.raises(ValueError, match="outside"):
        law(grid.new_tensor([[1.1]]))
    train_x = grid.new_tensor([[0.0], [0.2], [0.4]])
    train_y = law(train_x).detach().unsqueeze(-1)
    model = SingleTaskGP(
        train_x,
        train_y,
        train_Yvar=torch.full_like(train_y, 0.001),
        mean_module=PhysicsMean(law),
        outcome_transform=None,
    )
    model.eval()
    future = query[2:]
    forecast = joint_forecast(model, future, num_samples=4)
    torch.testing.assert_close(forecast.mean[:, 0], law(future))
    assert forecast.samples.shape == (4, 2, 1)
    assert torch.isfinite(forecast.samples).all()


def test_trajectory_interpolation_gradient_and_state_dict():
    grid = torch.linspace(0, 1, 11, dtype=torch.double)

    def rhs(t, state):
        return torch.ones_like(state)

    law = PhysicalTrajectory(rhs, grid.new_tensor([2.0, 3.0]), grid, component=1, time_dim=1)
    query = grid.new_tensor([[4.0, 0.15], [5.0, 0.83]]).requires_grad_()
    torch.testing.assert_close(law(query), 3 + query[:, 1])
    grad = torch.autograd.grad(law(query).sum(), query)[0]
    torch.testing.assert_close(grad, grid.new_tensor([[0.0, 1.0], [0.0, 1.0]]))
    restored = PhysicalTrajectory(rhs, grid.new_zeros(2), grid, component=1, time_dim=1)
    restored.load_state_dict(law.state_dict())
    torch.testing.assert_close(restored(query), law(query))
