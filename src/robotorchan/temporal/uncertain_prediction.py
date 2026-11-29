"""Joint moment matching across user-specified uncertain-input scenarios."""

import torch
from torch import Tensor


def scenario_predictive_moments(
    model,
    scenarios: Tensor,
    *,
    weights: Tensor | None = None,
    covariance_layout: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Integrate joint Gaussian predictions across discrete input scenarios.

    scenarios has shape (s,...,q,d), with each scenario specifying the
    entire candidate batch, allowing correlated clock/environment errors.
    Return mean (...,q,m) and point-major covariance (...,q*m,q*m).
    The mixture is generally not Gaussian; these are its first two moments.
    For multiple outputs explicitly specify point_major or output_major
    according to the model's covariance contract. No independence across q
    is assumed.
    """
    if (
        scenarios.ndim < 3
        or not scenarios.shape[0]
        or not scenarios.shape[-2]
        or not scenarios.is_floating_point()
        or not torch.isfinite(scenarios).all()
    ):
        raise ValueError("scenarios must be finite floating (s,...,q,d)")
    if covariance_layout not in (None, "point_major", "output_major"):
        raise ValueError("invalid covariance layout")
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
        if cov.shape[-2:] != (q * m, q * m):
            raise ValueError("scenario integration requires a full Gaussian covariance")
        if m > 1 and covariance_layout is None:
            raise ValueError("multitask predictions require an explicit covariance layout")
        if m > 1 and covariance_layout == "output_major":
            order = torch.arange(q * m, device=X.device).reshape(m, q).T.flatten()
            cov = cov[..., order, :][..., :, order]
        means.append(mean)
        covariances.append(cov)
    mean = torch.stack(means)
    cov = torch.stack(covariances)
    w = weights.reshape(s, *([1] * (mean.ndim - 1)))
    total_mean = (w * mean).sum(0)
    delta = (mean - total_mean).flatten(-2)
    total_cov = (w * (cov + delta.unsqueeze(-1) * delta.unsqueeze(-2))).sum(0)
    return total_mean, (total_cov + total_cov.transpose(-1, -2)) * 0.5
