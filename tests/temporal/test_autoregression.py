"""NAR/NARX feature alignment, availability, and native GP integration."""

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.optim import optimize_acqf

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal import autoregressive_features, autoregressive_rows


def test_narx_lag_order_and_multi_horizon():
    t = torch.arange(8, dtype=torch.double)
    y = torch.stack((t, -t), dim=-1)
    u = (10 + t)[:, None]
    data = autoregressive_rows(
        t, y, response_lags=[1, 0], exogenous=u, exogenous_lags=[2, 0], horizons=[1, 3]
    )
    torch.testing.assert_close(data.decision_rows, torch.tensor([2, 3, 4]))
    torch.testing.assert_close(data.X[0], t.new_tensor([1, -1, 2, -2, 10, 12]))
    torch.testing.assert_close(data.Y[0], t.new_tensor([3, -3, 5, -5]))
    torch.testing.assert_close(data.target_rows[0], torch.tensor([3, 5]))
    X, rows = autoregressive_features(
        t, y, response_lags=[1, 0], exogenous=u, exogenous_lags=[2, 0]
    )
    assert rows[-1] == 7
    torch.testing.assert_close(X[: len(data.X)], data.X)


def test_delayed_inputs_and_series_isolation():
    t = torch.arange(5, dtype=torch.double).repeat_interleave(2)
    ids = torch.arange(2).repeat(5)
    y = (t + 100 * ids)[:, None]
    u = y + 10
    available = t.clone()
    available[4] = 4
    external_available = t.clone()
    external_available[7] = 4
    X, rows = autoregressive_features(
        t,
        y,
        response_lags=[0, 1],
        exogenous=u,
        exogenous_lags=[0],
        series_ids=ids,
        available_times=available,
        exogenous_available_times=external_available,
    )
    assert rows.tolist() == [2, 3, 5, 8, 9]
    torch.testing.assert_close(X[1], t.new_tensor([101, 100, 111]))
    prefix, prefix_rows = autoregressive_features(
        t[:6],
        y[:6],
        response_lags=[0, 1],
        exogenous=u[:6],
        exogenous_lags=[0],
        series_ids=ids[:6],
        available_times=available[:6],
        exogenous_available_times=external_available[:6],
    )
    torch.testing.assert_close(prefix_rows, rows[:3])
    torch.testing.assert_close(prefix, X[:3])


def test_narx_fit_and_fixed_history_candidate():
    torch.manual_seed(6)
    t = torch.arange(18, dtype=torch.double)
    u = torch.rand(18, 1, dtype=t.dtype)
    y = torch.zeros_like(u)
    for i in range(1, len(t)):
        y[i] = 0.6 * y[i - 1] + 1 - (u[i - 1] - 0.7).square()
    data = autoregressive_rows(t, y, response_lags=[0, 1], exogenous=u, exogenous_lags=[0])
    model = SingleTaskGP(data.X, data.Y)
    model.fit(optimizer_kwargs={"options": {"maxiter": 25}})
    X, rows = autoregressive_features(t, y, response_lags=[0, 1], exogenous=u, exogenous_lags=[0])
    assert rows[-1] == len(t) - 1
    history = X[-1, :2]
    acq = LogExpectedImprovement(model, best_f=data.Y.max())
    bounds = torch.stack(
        (torch.cat((history - 1, t.new_zeros(1))), torch.cat((history + 1, t.new_ones(1))))
    )
    candidate, value = optimize_acqf(
        acq,
        bounds,
        q=1,
        num_restarts=2,
        raw_samples=16,
        fixed_features={0: history[0].item(), 1: history[1].item()},
    )
    torch.testing.assert_close(candidate[0, :2], history)
    assert 0 <= candidate[0, 2] <= 1
    assert torch.isfinite(value).all()
    assert torch.isfinite(model.posterior(candidate).mean).all()


def test_invalid_and_empty_rows():
    t = torch.arange(3, dtype=torch.double)
    y = t[:, None]
    with pytest.raises(ValueError, match="unique"):
        autoregressive_features(t, y, response_lags=[0, 0])
    with pytest.raises(ValueError, match="positive"):
        autoregressive_rows(t, y, response_lags=[0], horizons=[0])
    data = autoregressive_rows(t, y, response_lags=[4])
    assert data.X.shape == (0, 1)
    assert data.Y.shape == (0, 1)
    assert data.target_rows.shape == (0, 1)
