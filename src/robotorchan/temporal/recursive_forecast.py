"""Recursive NAR forecasting with coherent Gaussian trajectory sampling."""

import math
from collections.abc import Sequence

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.posteriors.posterior_list import PosteriorList
from torch import Tensor

from robotorchan.temporal.forecast import ForecastResult


def _point_covariance(posterior, q: int, m: int, layout: str) -> Tensor:
    """Convert native Gaussian or independent scalar-list covariance to point-major."""
    if isinstance(posterior, PosteriorList):
        if len(posterior.posteriors) != m:
            raise ValueError("Expected one scalar Gaussian posterior per output")
        blocks = [_point_covariance(member, q, 1, layout) for member in posterior.posteriors]
        cov = torch.stack(blocks, dim=-3)
        eye = torch.eye(m, device=cov.device, dtype=cov.dtype)
        return torch.einsum("...aij,ab->...iajb", cov, eye).flatten(-4, -3).flatten(-2)
    if not isinstance(posterior, GPyTorchPosterior):
        raise ValueError("Pathwise recursion requires Gaussian posteriors with full covariance")
    cov = posterior.distribution.covariance_matrix
    if cov.shape[-2:] != (q * m, q * m):
        raise ValueError("Unexpected Gaussian posterior covariance shape")
    if m > 1 and layout == "output_major":
        order = torch.arange(q * m, device=cov.device).reshape(m, q).T.flatten()
        cov = cov[..., order, :][..., :, order]
    return cov


def recursive_forecast(
    model: Model,
    history: Tensor,
    *,
    steps: int,
    response_lags: Sequence[int | float],
    future_features: Tensor | None = None,
    num_samples: int = 0,
    observation_noise: bool = True,
    history_times: Tensor | None = None,
    target_times: Tensor | None = None,
    max_age: float | None = None,
    covariance_layout: str = "point_major",
) -> ForecastResult:
    """Forecast multivariate NAR trajectories from a fitted GP posterior.

    history is (n, m), lag-major features follow autoregressive_rows.
    Without timestamps lags are observation steps. With both timestamp
    vectors they are elapsed durations relative to the preceding decision
    time (the last history time or previous simulated target time).
    All history must be available at the origin. Future features are
    known or scenario-supplied decision-aligned covariates, not labels.

    Mean plug-in omits input uncertainty. Pathwise sampling conditions the
    joint Gaussian posterior on earlier draws in each trajectory.
    Independent scalar ModelList members retain temporal dependence but
    have no cross-output covariance. Native multitask Gaussian posteriors
    preserve both. Set covariance_layout to the native posterior ordering
    (point_major or output_major). The fitted model is not updated.
    """
    if (
        history.ndim != 2
        or not len(history)
        or not history.shape[-1]
        or not history.is_floating_point()
        or not torch.isfinite(history).all()
    ):
        raise ValueError("Expected finite history of shape (n, m)")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(num_samples) is not int or num_samples < 0:
        raise ValueError("num_samples must be a nonnegative integer")
    if not response_lags or len(set(response_lags)) != len(response_lags):
        raise ValueError("Expected unique nonnegative lags")
    if (history_times is None) != (target_times is None):
        raise ValueError("Supply both history_times and target_times")
    elapsed = history_times is not None
    if elapsed:
        for times, size in ((history_times, len(history)), (target_times, steps)):
            if (
                times.shape != (size,)
                or times.dtype != history.dtype
                or times.device != history.device
                or not torch.isfinite(times).all()
                or (times[1:] <= times[:-1]).any()
            ):
                raise ValueError("Times must be aligned, finite and strictly increasing")
        if target_times[0] <= history_times[-1]:
            raise ValueError("Target times must follow history")
        if any(not math.isfinite(lag) or lag < 0 for lag in response_lags):
            raise ValueError("Expected finite nonnegative elapsed lags")
        if max_age is not None and (not math.isfinite(max_age) or max_age < 0):
            raise ValueError("max_age must be finite and nonnegative")
    elif (
        any(type(lag) is not int or lag < 0 for lag in response_lags)
        or len(history) <= max(response_lags)
        or max_age is not None
    ):
        raise ValueError("Expected observation-step lags covered by history")
    if future_features is not None and (
        future_features.ndim != 2
        or len(future_features) != steps
        or future_features.dtype != history.dtype
        or future_features.device != history.device
        or not torch.isfinite(future_features).all()
    ):
        raise ValueError("Future features must align with steps and history dtype/device")
    if covariance_layout not in ("point_major", "output_major"):
        raise ValueError("Invalid covariance layout")
    m = history.shape[-1]
    if model.num_outputs != m:
        raise ValueError("Model outputs must match history channels")
    draws = max(num_samples, 1)
    h = history.expand(draws, -1, -1)
    visited, values, variances = [], [], []
    lags = history.new_tensor(response_lags)
    for k in range(steps):
        if elapsed:
            known_times = torch.cat((history_times, target_times[:k]))
            requested = known_times[-1] - lags
            idx = torch.searchsorted(known_times, requested, right=True) - 1
            if (idx < 0).any():
                raise ValueError("Insufficient elapsed lag history")
            if max_age is not None and (requested - known_times[idx] > max_age).any():
                raise ValueError("Elapsed lag exceeds max_age")
        else:
            idx = h.shape[-2] - 1 - lags.long()
        X = h[:, idx, :].flatten(-2)
        if future_features is not None:
            X = torch.cat((X, future_features[k].expand(draws, -1)), dim=-1)
        if not num_samples:
            posterior = model.posterior(X[:, None, :], observation_noise=observation_noise)
            next_y = posterior.mean[:, 0, :]
            variances.append(posterior.variance[:, 0, :])
        else:
            visited.append(X)
            joint = model.posterior(
                torch.stack(visited, dim=-2), observation_noise=observation_noise
            )
            mean = joint.mean.flatten(-2)
            cov = _point_covariance(joint, k + 1, m, covariance_layout)
            conditional_mean = mean[:, -m:]
            conditional_cov = cov[:, -m:, -m:]
            if k:
                old_cov = cov[:, :-m, :-m]
                cross = cov[:, :-m, -m:]
                eye = torch.eye(k * m, dtype=history.dtype, device=history.device)
                jitter = 1e-8 if history.dtype == torch.double else 1e-5
                chol = torch.linalg.cholesky(old_cov + jitter * eye)
                residual = torch.cat(values, dim=-1) - mean[:, :-m]
                alpha = torch.cholesky_solve(residual.unsqueeze(-1), chol)
                solved = torch.cholesky_solve(cross, chol)
                conditional_mean = conditional_mean + (cross.mT @ alpha).squeeze(-1)
                conditional_cov = conditional_cov - cross.mT @ solved
            conditional_cov = (conditional_cov + conditional_cov.mT) * 0.5
            if m == 1:
                next_y = conditional_mean + conditional_cov[:, 0, :].clamp_min(0).sqrt() * (
                    torch.randn_like(conditional_mean)
                )
            else:
                eigvals, eigvecs = torch.linalg.eigh(conditional_cov)
                root = eigvecs * eigvals.clamp_min(0).sqrt().unsqueeze(-2)
                noise = torch.randn_like(conditional_mean).unsqueeze(-1)
                next_y = conditional_mean + (root @ noise).squeeze(-1)
        values.append(next_y)
        h = torch.cat((h, next_y[:, None, :]), dim=-2)
    paths = torch.stack(values, dim=-2)
    if num_samples:
        return ForecastResult(paths.mean(0), paths.var(0, unbiased=False), paths)
    return ForecastResult(paths[0], torch.stack(variances, dim=-2)[0])
