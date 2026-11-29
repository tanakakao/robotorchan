"""Aggregate independently repeated measurements without merging nearby times."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TemporalReplicateData:
    """Exact design groups, empirical individual noise and mean noise."""

    X: Tensor
    Y: Tensor
    Yvar: Tensor
    replicate_variance: Tensor
    counts: Tensor
    inverse: Tensor


def temporal_replicates(
    X: Tensor,
    Y: Tensor,
    *,
    singleton_variance: float | None = None,
    noise_floor: float = 1e-6,
) -> TemporalReplicateData:
    """Group identical full design rows, including time and all context.

    Y is (n,m); missing values are NaN. Counts are per output. Groups with
    no observation in a channel retain NaN means and variances. A channel
    with one observation requires calibrated singleton_variance; it is
    not estimated from other time points. Replicates must be independent
    conditional on the same latent response.
    """
    if (
        X.ndim != 2
        or Y.ndim != 2
        or not len(X)
        or not X.shape[1]
        or not Y.shape[1]
        or len(X) != len(Y)
        or not X.is_floating_point()
        or X.dtype != Y.dtype
        or X.device != Y.device
        or not torch.isfinite(X).all()
        or torch.isinf(Y).any()
    ):
        raise ValueError("X and Y must be aligned floating matrices; NaN allowed only in Y")
    if not math.isfinite(noise_floor) or noise_floor <= 0:
        raise ValueError("noise_floor must be finite and positive")
    if singleton_variance is not None and (
        not math.isfinite(singleton_variance) or singleton_variance <= 0
    ):
        raise ValueError("singleton_variance must be finite and positive")
    unique, inverse = torch.unique(X, dim=0, sorted=True, return_inverse=True)
    means, variances, counts = [], [], []
    for i in range(len(unique)):
        values = Y[inverse == i]
        known = torch.isfinite(values)
        count = known.sum(dim=0)
        mean = torch.nanmean(values, dim=0)
        centered = torch.where(known, values - mean, 0.0)
        variance = centered.square().sum(dim=0) / (count - 1).clamp_min(1)
        if (count == 1).any():
            if singleton_variance is None:
                raise ValueError("singleton observations require calibrated singleton_variance")
            variance = torch.where(count == 1, singleton_variance, variance)
        variance = torch.where(count == 0, float("nan"), variance)
        means.append(mean)
        variances.append(variance)
        counts.append(count)
    count = torch.stack(counts)
    variance = torch.stack(variances)
    mean_noise = (variance / count.clamp_min(1)).clamp_min(noise_floor)
    return TemporalReplicateData(unique, torch.stack(means), mean_noise, variance, count, inverse)
