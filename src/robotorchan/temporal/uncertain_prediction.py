"""Joint moment matching across user-specified uncertain-input scenarios."""

import torch
from torch import Tensor


def scenario_predictive_moments(
    model, scenarios: Tensor, *, weights: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Integrate joint Gaussian predictions across discrete input scenarios.

    scenarios has shape (s,...,q,d), with each scenario specifying the
    entire candidate batch, allowing correlated clock/environment errors.
    Return mean (...,q,m) and point-major covariance (...,q*m,q*m).
    The mixture is generally not Gaussian; these are its first two moments.
    Models must return a scalar Gaussian posterior. No independence across
    q is assumed. Multitask covariance layout is intentionally not inferred.
    """
    if (
        scenarios.ndim < 3
        or not scenarios.shape[0]
        or not scenarios.shape[-2]
        or not scenarios.is_floating_point()
        or not torch.isfinite(scenarios).all()
    ):
        raise ValueError("scenarios must be finite floating (s,...,q,d)")
    s = scenarios.shape[0]
    if weights is None:
        weights = scenarios.new_full((s,), 1 / s)
    if (
        weights.shape != (s,)
        or weights.dtype != scenarios.dtype
        or weights.device != scenarios.device
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("weights must be finite nonnegative and have positive sum")
    weights = weights / weights.sum()
    means, covariances = [], []
    for X in scenarios:
        p = model.posterior(X)
        mean = p.mean
        q, m = mean.shape[-2:]
        cov = p.distribution.covariance_matrix
        if m != 1 or cov.shape[-2:] != (q, q):
            raise ValueError("scenario integration currently requires scalar Gaussian output")
        means.append(mean)
        covariances.append(cov)
    mean = torch.stack(means)
    cov = torch.stack(covariances)
    w = weights.reshape(s, *([1] * (mean.ndim - 1)))
    total_mean = (w * mean).sum(0)
    delta = (mean - total_mean).flatten(-2)
    total_cov = (w * (cov + delta.unsqueeze(-1) * delta.unsqueeze(-2))).sum(0)
    return total_mean, (total_cov + total_cov.transpose(-1, -2)) * 0.5
