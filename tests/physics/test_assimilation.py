import torch

from robotorchan.physics.data_assimilation.extended_kalman import extended_kalman_filter
from robotorchan.temporal.kalman import kalman_smoother


def test_linear_assimilation_and_missing_observation():
    times = torch.tensor([0.0, 1.0, 3.0], dtype=torch.double)
    observations = times.new_tensor([[2.0], [float("nan")], [1.0]])
    result = extended_kalman_filter(
        times,
        observations,
        times.new_zeros(1),
        times.new_ones((1, 1)),
        transition=lambda x, t0, t1: x,
        observation=lambda x, t: x,
        process_covariance=lambda x, t0, t1: x.new_zeros((1, 1)),
        observation_covariance=times.new_ones((1, 1)),
    )
    torch.testing.assert_close(result.filtered_mean[:, 0], times.new_tensor([1.0, 1.0, 1.0]))
    torch.testing.assert_close(
        result.filtered_covariance[:, 0, 0], times.new_tensor([0.5, 0.5, 1 / 3])
    )
    mean, cov = kalman_smoother(result)
    torch.testing.assert_close(mean, times.new_ones((3, 1)))
    torch.testing.assert_close(cov, times.new_full((3, 1, 1), 1 / 3))
    assert torch.isfinite(result.log_likelihood)


def test_joint_state_parameter_with_partial_sensor_missingness():
    times = torch.arange(5, dtype=torch.double)
    observations = torch.stack((2 * times, torch.full_like(times, float("nan"))), dim=-1)

    def transition(x, t0, t1):
        return torch.stack((x[0] + (t1 - t0) * x[1], x[1]))

    result = extended_kalman_filter(
        times,
        observations,
        times.new_zeros(2),
        torch.eye(2, dtype=times.dtype),
        transition=transition,
        observation=lambda x, t: x,
        process_covariance=lambda x, t0, t1: x.new_zeros((2, 2)),
        observation_covariance=0.01 * torch.eye(2, dtype=times.dtype),
    )
    assert abs(result.filtered_mean[-1, 1] - 2) < 0.01
    assert (torch.linalg.eigvalsh(result.filtered_covariance) >= 0).all()
    assert result.filtered_covariance[-1, 1, 1] < 0.01
