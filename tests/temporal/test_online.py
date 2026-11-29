import pytest
import torch

from robotorchan.temporal.kalman import kalman_filter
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
