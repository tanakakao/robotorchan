import torch
from botorch.models import SingleTaskGP

from robotorchan.physics import (
    ensemble_assimilation,
    sequential_discrepancy_update,
    transition_discrepancy_data,
)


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


def test_gp_corrected_transition_in_cubature_filter():
    times = torch.tensor([0.0, 0.5, 1.0], dtype=torch.double)
    train_x = times.new_tensor([[0.0, 0.0, 0.5], [0.5, 0.5, 0.5]])
    model = SingleTaskGP(train_x, times.new_full((2, 1), 0.5), outcome_transform=None)

    def physical(state, t0, t1):
        return state

    def posterior(state, t0, t1):
        features = torch.cat((state, t0.reshape(1), (t1 - t0).reshape(1)))
        return model.posterior(features[None])

    def corrected(state, t0, t1):
        return physical(state, t0, t1) + posterior(state, t0, t1).mean.reshape(1)

    def process_covariance(state, t0, t1):
        return posterior(state, t0, t1).variance.reshape(1, 1)

    observations = times.new_full((3, 1), float("nan"))
    result = ensemble_assimilation(
        times,
        observations,
        times.new_zeros(1),
        times.new_zeros((1, 1)),
        transition=corrected,
        observation=lambda state, time: state,
        process_covariance=process_covariance,
        observation_covariance=times.new_ones((1, 1)),
    )
    reference = posterior(times.new_zeros(1), times[0], times[1])
    torch.testing.assert_close(result.predicted_mean[1], reference.mean.reshape(1))
    torch.testing.assert_close(result.predicted_covariance[1], reference.variance.reshape(1, 1))
    assert result.predicted_mean[-1, 0] > 0
