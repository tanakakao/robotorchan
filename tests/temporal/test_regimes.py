"""Regime covariance, native exact GP integration and causal shift scores."""

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.optim import optimize_acqf

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal import (
    ChangePointKernel,
    ChangeWindowKernel,
    make_temporal_kernel,
    rolling_mean_shift,
)


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("window", [False, True])
def test_regime_covariance(hard, window):
    x = torch.tensor([[0.1, 0.0], [0.2, 0.3], [0.4, 0.6], [0.9, 1.0]]).double()
    before = make_temporal_kernel("rbf", time_dim=1)
    after = make_temporal_kernel("matern", time_dim=1)
    if window:
        kernel = ChangeWindowKernel(before, after, start=0.2, end=0.8, time_dim=1, hard=hard)
    else:
        kernel = ChangePointKernel(
            before,
            after,
            location=0.5,
            time_dim=1,
            hard=hard,
            learn_location=not hard,
            learn_width=not hard,
        )
    kernel = kernel.double()
    cov = kernel(x).to_dense()
    torch.testing.assert_close(cov, cov.T)
    assert torch.linalg.eigvalsh(cov).min() >= -1e-8
    torch.testing.assert_close(kernel(x, diag=True), cov.diagonal())
    torch.testing.assert_close(kernel(x[:2], x[2:]).to_dense(), cov[:2, 2:])
    changed = x.clone()
    changed[:, 0] += 100
    torch.testing.assert_close(kernel(changed).to_dense(), cov)
    if hard:
        assert cov[0, 2] == 0


def test_change_point_fit_and_candidate():
    t = torch.tensor([0.0, 0.1, 0.21, 0.34, 0.55, 0.65, 0.82, 1.0]).double()
    u = torch.linspace(0, 1, len(t), dtype=t.dtype)
    x = torch.stack((t, u), dim=-1)
    y = (torch.where(t < 0.5, t, 1 + torch.sin(10 * t)) + u).unsqueeze(-1)
    kernel = ChangePointKernel(
        make_temporal_kernel("rbf") * make_temporal_kernel("rbf", time_dim=1),
        make_temporal_kernel("matern") * make_temporal_kernel("rbf", time_dim=1),
        location=0.5,
        width=0.08,
    ).double()
    model = SingleTaskGP(x, y, covar_module=kernel)
    model.fit(optimizer_kwargs={"options": {"maxiter": 25}})
    assert kernel.width > 0
    future = x.new_tensor([[1.1, 0.2], [1.2, 0.8]])
    p = model.posterior(future)
    assert torch.isfinite(p.mean).all()
    assert torch.isfinite(p.variance).all()
    acq = LogExpectedImprovement(model, best_f=y.max())
    candidate, value = optimize_acqf(
        acq,
        bounds=x.new_tensor([[1.0, 0.0], [1.2, 1.0]]),
        q=1,
        num_restarts=2,
        raw_samples=16,
        fixed_features={0: 1.1},
    )
    torch.testing.assert_close(candidate[0, 0], x.new_tensor(1.1))
    assert torch.isfinite(value).all()


def test_rolling_shift_has_no_future_leakage():
    y = torch.tensor([[0.0], [0.1], [0.0], [0.1], [3.0], [3.1], [3.0], [3.1]])
    full = rolling_mean_shift(y, window=2)
    prefix = rolling_mean_shift(y[:6], window=2)
    torch.testing.assert_close(full[:6], prefix, equal_nan=True)
    assert torch.isnan(full[:3]).all()
    assert full[5] > full[3]
    y[4] = float("nan")
    assert torch.isnan(rolling_mean_shift(y, window=2)[4:8]).all()


def test_invalid_regime_parameters():
    k = make_temporal_kernel("rbf")
    with pytest.raises(ValueError, match="hard gates"):
        ChangePointKernel(k, k, location=0.5, hard=True)
    with pytest.raises(ValueError, match="strictly ordered"):
        ChangeWindowKernel(k, k, start=1.0, end=0.0)
