import pytest
import torch

from robotorchan.temporal.kalman import kalman_filter
from robotorchan.temporal.online import temporal_forgetting_weights, temporal_window_indices
from robotorchan.temporal.state_space import matern_state_space


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_chunked_filter_matches_full(nu):
    times = torch.tensor([0.0, 0.2, 0.5, 0.9, 1.4, 2.0], dtype=torch.double)
    y = times.sin()
    y[3] = torch.nan
    noise = torch.linspace(0.01, 0.03, len(times), dtype=times.dtype)
    system = matern_state_space(times.new_tensor(0.5), times.new_tensor(1.0), nu=nu)
    full = kalman_filter(system, times, y, noise)
    first = kalman_filter(system, times[:3], y[:3], noise[:3], retain_history=False)
    later = kalman_filter(
        system,
        times[3:],
        y[3:],
        noise[3:],
        initial_state=(times[2], first.filtered_mean[-1], first.filtered_covariance[-1]),
    )
    torch.testing.assert_close(later.filtered_mean, full.filtered_mean[3:])
    torch.testing.assert_close(later.filtered_covariance, full.filtered_covariance[3:])
    torch.testing.assert_close(first.log_likelihood + later.log_likelihood, full.log_likelihood)
    with pytest.raises(ValueError, match="initial_state"):
        kalman_filter(
            system,
            times[2:],
            y[2:],
            noise[2:],
            initial_state=(times[2], first.filtered_mean[-1], first.filtered_covariance[-1]),
        )


def test_temporal_window_and_forgetting():
    times = torch.tensor([3.0, 0.0, 4.0, 2.0, 1.0], dtype=torch.double)
    assert temporal_window_indices(times, as_of=3.0, max_count=2).tolist() == [3, 0]
    assert temporal_window_indices(times, as_of=3.0, max_age=1.0).tolist() == [3, 0]
    assert temporal_window_indices(times, as_of=-1.0).numel() == 0
    weights = temporal_forgetting_weights(times, as_of=3.0, half_life=1.0)
    torch.testing.assert_close(weights, times.new_tensor([1.0, 0.125, 0.0, 0.5, 0.25]))
    with pytest.raises(ValueError, match="half_life"):
        temporal_forgetting_weights(times, as_of=3.0, half_life=0.0)
