"""Lag basis projection, as-of alignment, common-fold selection and GP integration."""

import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.temporal import (
    autoregressive_rows,
    distributed_lag_features,
    elapsed_autoregressive_features,
    elapsed_autoregressive_rows,
    score_lag_candidates,
)


def test_distributed_lag_projection():
    history = torch.tensor([[[1.0, 10], [3, 30], [5, 50]]], dtype=torch.double)
    basis = history.new_tensor([[0.5, 1], [0.5, 0], [0, -1]])
    projected = distributed_lag_features(history, basis)
    torch.testing.assert_close(projected, history.new_tensor([[2, 20, -4, -40]]))


def test_elapsed_narx_alignment_and_delayed_inputs():
    t = torch.tensor([0.0, 0.5, 1.5, 2.0, 3.0], dtype=torch.double)
    y = t[:, None]
    u_t = t.new_tensor([0.0, 1.0, 2.0, 3.0])
    u = (10 + u_t)[:, None]
    available = u_t.clone()
    available[2] = 3.0
    query = t.new_tensor([2.0, 3.0])
    X, rows = elapsed_autoregressive_features(
        t,
        y,
        query,
        response_lags=[0.0, 1.0],
        exogenous=u,
        exogenous_times=u_t,
        exogenous_lags=[0.0, 1.0],
        exogenous_available_times=available,
    )
    torch.testing.assert_close(rows, torch.tensor([0, 1]))
    torch.testing.assert_close(X, t.new_tensor([[2, 0.5, 11, 11], [3, 2, 13, 12]]))
    data = elapsed_autoregressive_rows(
        t, y, response_lags=[0.0], horizons=[1.0], target_tolerance=0.5
    )
    torch.testing.assert_close(data.decision_rows, torch.tensor([0, 1, 2, 3]))
    torch.testing.assert_close(data.target_rows[:, 0], torch.tensor([2, 2, 4, 4]))


def test_common_fold_lag_selection():
    t = torch.arange(20, dtype=torch.double)
    y = t[:, None]
    candidates = {
        "short": autoregressive_rows(t, y, response_lags=[0]),
        "long": autoregressive_rows(t, y, response_lags=[0, 1, 2]),
    }
    available = t + 1

    def predict(train_x, train_y, test_x):
        assert train_x[:, 0].min() == 2
        assert train_y.max() + 1 < test_x[:, 0].min()
        return test_x[:, :1] + 1

    scores = score_lag_candidates(
        candidates,
        t,
        predict=predict,
        origins=[8.0, 12.0],
        test_duration=2.0,
        available_times=available,
    )
    assert scores == {"short": 0.0, "long": 0.0}


def test_multi_horizon_multioutput_gp():
    t = torch.linspace(0, 1, 14, dtype=torch.double)
    y = torch.stack((torch.sin(6 * t), torch.cos(6 * t)), dim=-1)
    data = autoregressive_rows(t, y, response_lags=[0, 1], horizons=[1, 2])
    model = SingleTaskGP(data.X, data.Y)
    model.fit(optimizer_kwargs={"options": {"maxiter": 15}})
    p = model.posterior(data.X[-2:])
    assert p.mean.shape == (2, 4)
    assert p.rsample(torch.Size([3])).shape == (3, 2, 4)
    assert torch.isfinite(p.variance).all()


def test_mixed_narx_q_batch():
    torch.manual_seed(73)
    t = torch.arange(16, dtype=torch.double)
    u = torch.rand_like(t)
    cat = t % 2
    external = torch.stack((u, cat), dim=-1)
    y = torch.zeros_like(t)
    for i in range(1, len(t)):
        y[i] = 0.6 * y[i - 1] + u[i - 1] + 0.2 * cat[i - 1]
    data = autoregressive_rows(
        t, y[:, None], response_lags=[0], exogenous=external, exogenous_lags=[0]
    )
    model = MixedSingleTaskGP(data.X, data.Y, cat_dims=[2])
    model.fit(optimizer_kwargs={"options": {"maxiter": 15}})
    acq = qLogExpectedImprovement(
        model, best_f=data.Y.max(), sampler=SobolQMCNormalSampler(torch.Size([32]), seed=73)
    )
    history = y[-1].item()
    candidate, value = optimize_acqf(
        acq,
        bounds=t.new_tensor([[history - 1, 0, 0], [history + 1, 1, 1]]),
        q=2,
        num_restarts=2,
        raw_samples=16,
        fixed_features={0: history, 2: 1.0},
        options={"maxiter": 20},
    )
    torch.testing.assert_close(candidate[:, 0], t.new_full((2,), history))
    torch.testing.assert_close(candidate[:, 2], t.new_ones(2))
    assert torch.isfinite(value).all()


def test_invalid_lag_basis():
    with pytest.raises(ValueError, match="compatible"):
        distributed_lag_features(torch.ones(2, 3), torch.ones(3, 1))
