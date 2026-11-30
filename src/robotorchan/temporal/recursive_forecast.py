"""Recursive NAR forecasting with coherent Gaussian trajectory sampling."""

from collections.abc import Sequence

import torch
from botorch.models.model import Model
from torch import Tensor

from robotorchan.temporal.forecast import ForecastResult


def recursive_forecast(
    model: Model,
    history: Tensor,
    *,
    steps: int,
    response_lags: Sequence[int],
    future_features: Tensor | None = None,
    num_samples: int = 0,
    observation_noise: bool = True,
) -> ForecastResult:
    """Forecast scalar NAR trajectories using the fitted GP posterior.

    history is (n, 1), with the last row at the forecast origin. Lag zero
    selects that row. Optional future_features is (steps, p), appended
    after the response lags at each step. It contains only covariates
    known at the origin, or a supplied scenario.

    num_samples=0 uses recursive posterior means and plug-in marginal
    variances, which omit uncertainty in previous predicted inputs.
    num_samples>0 draws an entire path by conditioning the joint
    posterior at all visited inputs on earlier draws in that path.
    This preserves GP dependence rather than drawing independently
    from the one-step marginal at each recursive step.

    Gaussian scalar posteriors with full covariance are required for
    pathwise sampling. The fitted model is never changed. This dense
    reference algorithm is intended for modest trajectory lengths.
    """
    if (
        history.ndim != 2
        or history.shape[-1] != 1
        or not history.is_floating_point()
        or not torch.isfinite(history).all()
    ):
        raise ValueError("Expected finite scalar history of shape (n, 1)")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(num_samples) is not int or num_samples < 0:
        raise ValueError("num_samples must be a nonnegative integer")
    if (
        not response_lags
        or any(type(lag) is not int or lag < 0 for lag in response_lags)
        or len(set(response_lags)) != len(response_lags)
        or len(history) <= max(response_lags)
    ):
        raise ValueError("Expected unique nonnegative lags covered by history")
    if future_features is not None and (
        future_features.ndim != 2
        or len(future_features) != steps
        or future_features.dtype != history.dtype
        or future_features.device != history.device
        or not torch.isfinite(future_features).all()
    ):
        raise ValueError("Future features must align with steps and history dtype/device")
    if model.num_outputs != 1:
        raise ValueError("Recursive forecasting currently requires a scalar model")
    lags = torch.tensor(response_lags, device=history.device, dtype=torch.long)
    draws = max(num_samples, 1)
    h = history[:, 0].expand(draws, -1)
    visited = []
    values = []
    variances = []
    for k in range(steps):
        X = h[:, h.shape[-1] - 1 - lags]
        if future_features is not None:
            X = torch.cat((X, future_features[k].expand(draws, -1)), dim=-1)
        if not num_samples:
            posterior = model.posterior(X[:, None, :], observation_noise=observation_noise)
            mean = posterior.mean[:, 0, 0]
            variance = posterior.variance[:, 0, 0]
            next_y = mean
            variances.append(variance)
        else:
            visited.append(X)
            joint = model.posterior(
                torch.stack(visited, dim=-2), observation_noise=observation_noise
            )
            mean = joint.mean[..., 0]
            cov = joint.mvn.covariance_matrix
            if k:
                old_cov = cov[:, :-1, :-1]
                cross = cov[:, :-1, -1:]
                eye = torch.eye(k, dtype=history.dtype, device=history.device)
                jitter = 1e-8 if history.dtype == torch.double else 1e-5
                chol = torch.linalg.cholesky(old_cov + jitter * eye)
                residual = torch.stack(values, dim=-1) - mean[:, :-1]
                alpha = torch.cholesky_solve(residual.unsqueeze(-1), chol)
                solved = torch.cholesky_solve(cross, chol)
                conditional_mean = mean[:, -1] + (cross * alpha).sum(dim=(-2, -1))
                conditional_var = cov[:, -1, -1] - (cross * solved).sum(dim=(-2, -1))
            else:
                conditional_mean = mean[:, -1]
                conditional_var = cov[:, -1, -1]
            next_y = conditional_mean + conditional_var.clamp_min(0).sqrt() * torch.randn_like(
                conditional_mean
            )
        values.append(next_y)
        h = torch.cat((h, next_y[:, None]), dim=-1)
    paths = torch.stack(values, dim=-1).unsqueeze(-1)
    if num_samples:
        return ForecastResult(paths.mean(0), paths.var(0, unbiased=False), paths)
    return ForecastResult(paths[0], torch.stack(variances, dim=-1)[0, :, None])
