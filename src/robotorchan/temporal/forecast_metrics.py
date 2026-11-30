"""Forecast evaluation over origins, preserving horizon and channel axes."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.temporal.forecast import ForecastResult


@dataclass(frozen=True)
class ForecastMetrics:
    """Per-horizon/channel scores and counts; energy score per complete origin."""

    count: Tensor
    rmse: Tensor
    mae: Tensor
    gaussian_nlpd: Tensor
    coverage: Tensor
    interval_width: Tensor
    crps: Tensor | None
    energy_score: Tensor | None


def evaluate_forecast(
    result: ForecastResult,
    targets: Tensor,
    *,
    interval: float = 0.95,
) -> ForecastMetrics:
    """Evaluate (origins, horizons, channels) forecasts.

    NaN targets are excluded per horizon/channel. Gaussian NLPD is a
    moment-based diagnostic, not the density of a non-Gaussian mixture.
    With draws, intervals and CRPS use the empirical distribution;
    otherwise they use a Gaussian approximation. Energy score is computed
    only for origins with complete targets and uses joint trajectories.
    """
    mean, variance = result.mean, result.variance
    if targets.ndim != 3 or targets.shape != mean.shape or variance.shape != mean.shape:
        raise ValueError("Expected aligned (origins, horizons, channels) tensors")
    if not all(targets.shape) or not targets.is_floating_point():
        raise ValueError("Expected nonempty floating targets")
    if any(t.dtype != targets.dtype or t.device != targets.device for t in (mean, variance)):
        raise ValueError("Forecast moments must share target dtype and device")
    if (
        torch.isinf(targets).any()
        or not torch.isfinite(mean).all()
        or not torch.isfinite(variance).all()
        or (variance < 0).any()
    ):
        raise ValueError("Expected finite moments, nonnegative variance and optional NaN targets")
    if not math.isfinite(interval) or not 0 < interval < 1:
        raise ValueError("interval must lie strictly between zero and one")
    valid = torch.isfinite(targets)
    count = valid.sum(0)
    y = torch.where(valid, targets, mean)

    def average(tensor):
        total = torch.where(valid, tensor, 0.0).sum(0)
        return torch.where(count > 0, total / count.clamp_min(1), float("nan"))

    error = y - mean
    var = variance.clamp_min(torch.finfo(variance.dtype).eps)
    sd = var.sqrt()
    nlpd = 0.5 * (math.log(2 * math.pi) + var.log() + error.square() / var)
    samples = result.samples
    energy = None
    if samples is None:
        z = torch.special.ndtri(mean.new_tensor((1 + interval) / 2))
        low, high = mean - z * sd, mean + z * sd
        standardized = error / sd
        cdf = torch.special.ndtr(standardized)
        pdf = (-0.5 * standardized.square()).exp() / math.sqrt(2 * math.pi)
        crps = sd * (standardized * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))
    else:
        if (
            samples.ndim != 4
            or samples.shape[1:] != targets.shape
            or not len(samples)
            or samples.dtype != targets.dtype
            or samples.device != targets.device
            or not torch.isfinite(samples).all()
        ):
            raise ValueError("Expected finite aligned trajectory draws")
        levels = samples.new_tensor([(1 - interval) / 2, (1 + interval) / 2])
        low, high = torch.quantile(samples, levels, dim=0)
        ordered = samples.sort(dim=0).values
        n = len(samples)
        ranks = torch.arange(1, n + 1, device=samples.device, dtype=samples.dtype)
        coeff = (2 * ranks - n - 1).reshape(n, 1, 1, 1)
        crps = (samples - y).abs().mean(0) - (ordered * coeff).sum(0) / n**2
        complete = valid.flatten(1).all(-1)
        paths = samples[:, complete].flatten(2).transpose(0, 1)
        if paths.shape[0]:
            first = (paths - targets[complete].flatten(1)[:, None]).norm(dim=-1).mean(-1)
            # Block pair distances to bound intermediate memory.
            pair_sum = first.new_zeros(first.shape)
            for block in paths.split(128, dim=1):
                pair_sum += torch.cdist(block, paths).sum(dim=(-2, -1))
            energy = first - pair_sum / (2 * n**2)
        else:
            energy = targets.new_empty(0)
    return ForecastMetrics(
        count,
        average(error.square()).sqrt(),
        average(error.abs()),
        average(nlpd),
        average(((y >= low) & (y <= high)).to(mean)),
        average(high - low),
        average(crps),
        energy,
    )
