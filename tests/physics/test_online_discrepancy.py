import torch
from botorch.models import SingleTaskGP

from robotorchan.physics import sequential_discrepancy_update, transition_discrepancy_data


def test_sequential_discrepancy_matches_conditioned_gp():
    x = torch.tensor([[0.0], [0.5]], dtype=torch.double)
    y = x.new_tensor([[0.1], [0.3]])
    model = SingleTaskGP(x, y, outcome_transform=None)
    future = x.new_tensor([[0.7], [0.8], [0.9]])
    observations = x.new_tensor([[1.5], [float("nan")], [2.0]])

    def baseline(inputs):
        return inputs[:, 0] * 2

    first = model.posterior(future[:1])
    result = sequential_discrepancy_update(model, future, observations, baseline)
    torch.testing.assert_close(result.mean[0], first.mean.reshape(1) + baseline(future[:1]))
    updated = model.condition_on_observations(
        X=future[:1], Y=observations[:1] - baseline(future[:1])[:, None]
    )
    expected = updated.posterior(future[1:])
    torch.testing.assert_close(result.mean[1:], expected.mean + baseline(future[1:])[:, None])
    torch.testing.assert_close(result.variance[1:], expected.variance)
    assert result.model.train_inputs[0].shape[-2] == 4
    assert model.train_inputs[0].shape[-2] == 2


def test_transition_discrepancy_data_irregular_and_missing():
    times = torch.tensor([0.0, 0.5, 2.0, 3.0, 4.0], dtype=torch.double)
    states = times.new_tensor([[1.0], [2.0], [float("nan")], [5.0], [8.0]])
    x, y = transition_discrepancy_data(times, states, lambda state, t0, t1: state + (t1 - t0))
    torch.testing.assert_close(x, times.new_tensor([[1.0, 0.0, 0.5], [5.0, 3.0, 1.0]]))
    torch.testing.assert_close(y, times.new_tensor([[0.5], [2.0]]))
