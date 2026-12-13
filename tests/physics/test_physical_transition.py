import pytest
import torch

from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicalTransition, PhysicsMean
from robotorchan.temporal import autoregressive_rows, recursive_forecast


def test_physical_transition_irregular_forcing_and_gradient():
    x = torch.tensor([[1.0, 0.0, 0.2, 2.0], [3.0, 0.4, 0.5, 4.0]], dtype=torch.double)
    x.requires_grad_()

    def rhs(t, state, control):
        return t.unsqueeze(-1) + control

    law = PhysicalTransition(rhs, state_dim=1, substeps=2)
    t, h, u = x[:, 1], x[:, 2], x[:, 3]
    expected = x[:, 0] + (t + u) * h + h.square() / 2
    torch.testing.assert_close(law(x), expected)
    torch.testing.assert_close(law(x.expand(2, -1, -1)), expected.expand(2, -1))
    torch.testing.assert_close(
        torch.autograd.grad(law(x).sum(), x)[0],
        torch.stack((torch.ones_like(h), h, t + u + h, h), dim=-1),
    )
    rate = PhysicalTransition(rhs, state_dim=1, rate_only=True)
    torch.testing.assert_close(rate(x[:, [0, 1, 3]]), t + u)
    bad = x.detach().clone()
    bad[:, 2] = 0
    with pytest.raises(ValueError, match="duration"):
        law(bad)


def test_physical_transition_recursive_gp():
    times = torch.linspace(0, 1, 11, dtype=torch.double)
    states = (1 + times.square()).unsqueeze(-1)
    data = autoregressive_rows(times, states, response_lags=[0])
    decision_times = times[data.decision_rows]
    durations = times[data.target_rows[:, 0]] - decision_times
    train_x = torch.cat((data.X, decision_times[:, None], durations[:, None]), dim=-1)

    def rhs(t, state, control):
        return 2 * t.unsqueeze(-1)

    law = PhysicalTransition(rhs, state_dim=1)
    model = SingleTaskGP(
        train_x,
        data.Y,
        train_Yvar=torch.full_like(data.Y, 0.001),
        mean_module=PhysicsMean(law),
        outcome_transform=None,
    )
    model.eval()
    features = times.new_tensor([[1.0, 0.1], [1.1, 0.2], [1.3, 0.1]])
    result = recursive_forecast(
        model,
        states[-1:],
        steps=3,
        response_lags=[0],
        future_features=features,
        observation_noise=False,
    )
    expected = 1 + times.new_tensor([1.1, 1.3, 1.4]).square()
    torch.testing.assert_close(result.mean[:, 0], expected)
    torch.manual_seed(42)
    sampled = recursive_forecast(
        model,
        states[-1:],
        steps=3,
        response_lags=[0],
        future_features=features,
        num_samples=8,
        observation_noise=False,
    )
    assert sampled.samples.shape == (8, 3, 1)
    assert torch.isfinite(sampled.samples).all()
