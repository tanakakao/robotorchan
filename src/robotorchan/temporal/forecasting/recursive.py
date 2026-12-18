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
    sample_batch_size: int | None = None,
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
    sample_batch_size limits simultaneous paths without truncating their
    dependence. Block Cholesky updates reuse earlier factors; jitter is
    relative to the current block scale. Model covariance construction
    still grows with the horizon.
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
    if sample_batch_size is not None and (
        type(sample_batch_size) is not int or sample_batch_size < 1
    ):
        raise ValueError("sample_batch_size must be a positive integer")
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
    if sample_batch_size is not None and num_samples > sample_batch_size:
        batches = []
        for start in range(0, num_samples, sample_batch_size):
            result = recursive_forecast(
                model,
                history,
                steps=steps,
                response_lags=response_lags,
                future_features=future_features,
                num_samples=min(sample_batch_size, num_samples - start),
                observation_noise=observation_noise,
                history_times=history_times,
                target_times=target_times,
                max_age=max_age,
                covariance_layout=covariance_layout,
            )
            batches.append(result.samples)
        paths = torch.cat(batches)
        return ForecastResult(paths.mean(0), paths.var(0, unbiased=False), paths)
    draws = max(num_samples, 1)
    h = history.expand(draws, -1, -1)
    visited, values, variances = [], [], []
    lags = history.new_tensor(response_lags)
    factor = None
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
            if factor is not None:
                cross = cov[:, :-m, -m:]
                residual = torch.cat(values, dim=-1) - mean[:, :-m]
                projected = torch.linalg.solve_triangular(factor, cross, upper=False)
                whitened = torch.linalg.solve_triangular(
                    factor, residual.unsqueeze(-1), upper=False
                )
                conditional_mean = conditional_mean + (projected.mT @ whitened).squeeze(-1)
                conditional_cov = conditional_cov - projected.mT @ projected
            conditional_cov = (conditional_cov + conditional_cov.mT) * 0.5
            if not torch.isfinite(conditional_cov).all():
                raise RuntimeError("Nonfinite recursive conditional covariance")
            # Stabilize each appended block without recomputing the old factor.
            # Jitter is numerical regularization, not physical observation noise.
            scale = cov[:, -m:, -m:].diagonal(dim1=-2, dim2=-1).abs().amax(-1)
            scale = scale.clamp_min(torch.finfo(history.dtype).tiny)
            tolerance = 100 * torch.finfo(history.dtype).eps * scale
            eigenvalues, eigenvectors = torch.linalg.eigh(conditional_cov)
            if (eigenvalues < -tolerance[:, None] * max(10, k * m)).any():
                raise RuntimeError("Recursive conditional covariance is not positive semidefinite")
            root = eigenvectors * eigenvalues.clamp_min(0).sqrt().unsqueeze(-2)
            noise = torch.randn_like(conditional_mean).unsqueeze(-1)
            next_y = conditional_mean + (root @ noise).squeeze(-1)
            if k + 1 < steps:
                eye = torch.eye(m, dtype=history.dtype, device=history.device)
                repaired = (eigenvectors * eigenvalues.clamp_min(0).unsqueeze(-2)) @ eigenvectors.mT
                block = torch.linalg.cholesky(repaired + tolerance[:, None, None] * eye)
                if factor is None:
                    factor = block
                else:
                    top = torch.cat((factor, factor.new_zeros(draws, k * m, m)), dim=-1)
                    bottom = torch.cat((projected.mT, block), dim=-1)
                    factor = torch.cat((top, bottom), dim=-2)
        values.append(next_y)
        h = torch.cat((h, next_y[:, None, :]), dim=-2)
    paths = torch.stack(values, dim=-2)
    if num_samples:
        return ForecastResult(paths.mean(0), paths.var(0, unbiased=False), paths)
    return ForecastResult(paths[0], torch.stack(variances, dim=-2)[0])
