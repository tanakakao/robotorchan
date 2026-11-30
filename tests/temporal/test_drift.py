import math

import pytest
import torch

from robotorchan.temporal.drift import CUSUMState, RetrainingPolicy, predictive_residuals


def test_predictive_residuals_and_nlpd():
    y = torch.tensor([[1.0, 4.0], [float("nan"), 2.0]], dtype=torch.double)
    mean = torch.zeros_like(y)
    variance = torch.full_like(y, 4.0)
    z, nlpd = predictive_residuals(y, mean, variance)
    torch.testing.assert_close(z, y / 2, equal_nan=True)
    torch.testing.assert_close(nlpd, 0.5 * (math.log(8 * math.pi) + z.square()), equal_nan=True)
    with pytest.raises(ValueError, match="positive variance"):
        predictive_residuals(y, mean, torch.zeros_like(y))


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_cusum_persistent_signed_shift(sign):
    state = CUSUMState()
    for _ in range(3):
        state, alarm = state.update(sign * 0.1)
        assert not alarm
    for _ in range(3):
        state, alarm = state.update(sign * 2.0)
        assert not alarm
    state, alarm = state.update(sign * 2.0)
    assert alarm
    assert max(state.positive, state.negative) == 6.0
    assert state.count == 7
    unchanged, alarm = state.update(float("nan"))
    assert unchanged == state
    assert not alarm


def test_adaptive_retraining_priority():
    policy = RetrainingPolicy(min_interval=3, max_interval=10)
    assert policy.decide(0.0, observations_since_fit=1) == "update"
    assert policy.decide(4.0, observations_since_fit=2) == "update"
    assert policy.decide(4.0, observations_since_fit=3) == "forget"
    assert policy.decide(6.0, observations_since_fit=1) == "window_refit"
    assert policy.decide(6.0, observations_since_fit=10) == "window_refit"
    assert policy.decide(float("nan"), observations_since_fit=10) == "full_refit"
    with pytest.raises(ValueError, match="thresholds"):
        RetrainingPolicy(warning_threshold=6.0)
