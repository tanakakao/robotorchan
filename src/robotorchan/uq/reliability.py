"""Threshold risk under explicit input laws and optional Gaussian predictions."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from torch import Tensor
from torch.distributions import Distribution, Independent, MultivariateNormal, Normal

from robotorchan.uq.propagation import _scalar_response, sample_inputs


@dataclass(frozen=True)
class RiskResult:
    """Probability estimate and sampling diagnostics, not posterior credibility."""

    probability: Tensor
    standard_error: Tensor
    confidence_interval: Tensor
    effective_sample_size: Tensor
    n_samples: int
    confidence_level: float


def _event_values(
    model: Model | Callable[[Tensor], Tensor],
    inputs: Tensor,
    threshold: float,
    upper: bool,
    output_index: int | None,
    batch_size: int,
    predictive: bool,
    observation_noise: bool,
) -> Tensor:
    if isinstance(model, Model) and model.training:
        raise ValueError("Set the model to evaluation mode.")
    if predictive and not isinstance(model, Model):
        raise ValueError("Predictive risk requires a BoTorch model.")
    if observation_noise and not predictive:
        raise ValueError("Observation noise requires predictive risk.")
    values = []
    with torch.no_grad():
        for x in inputs.split(batch_size):
            if isinstance(model, Model):
                posterior = model.posterior(x.unsqueeze(-2), observation_noise=observation_noise)
                mean = _scalar_response(posterior.mean.squeeze(-2), len(x), output_index)
            else:
                mean = _scalar_response(model(x), len(x), output_index)
            delta = mean - threshold if upper else threshold - mean
            event = (delta > 0).to(mean)
            if predictive:
                if type(posterior) is not GPyTorchPosterior:
                    raise ValueError("Predictive risk requires a Gaussian posterior.")
                var = _scalar_response(posterior.variance.squeeze(-2), len(x), output_index)
                if (var < 0).any():
                    raise ValueError("Posterior variance must be nonnegative.")
                std = var.sqrt()
                safe = torch.where(std > 0, std, torch.ones_like(std))
                event = torch.where(std > 0, torch.special.ndtr(delta / safe), event)
            values.append(event)
    return torch.cat(values).double()


def _gaussian(law: Distribution) -> MultivariateNormal:
    if isinstance(law, MultivariateNormal) and not law.batch_shape:
        return law
    if isinstance(law, Normal) and not law.batch_shape:
        return MultivariateNormal(law.loc.reshape(1), scale_tril=law.scale.reshape(1, 1))
    if (
        isinstance(law, Independent)
        and isinstance(law.base_dist, Normal)
        and len(law.event_shape) == 1
        and not law.batch_shape
    ):
        return MultivariateNormal(law.base_dist.loc, scale_tril=torch.diag(law.base_dist.scale))
    raise ValueError("Importance sampling requires unbatched Gaussian laws.")


def threshold_probability(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution],
    threshold: float,
    n_samples: int = 4096,
    *,
    upper: bool = True,
    seed: int | None = None,
    output_index: int | None = None,
    batch_size: int = 256,
    predictive: bool = False,
    observation_noise: bool = False,
    proposal: Distribution | None = None,
    confidence_level: float = 0.95,
) -> RiskResult:
    """Estimate strict threshold exceedance (or undershoot) using iid MC.

    With predictive=True integrate Gaussian conditional tail probabilities.
    A Gaussian proposal enables ordinary, not self-normalized, importance
    sampling. Proposal support must cover the target. Intervals are Wilson
    for binary iid MC and asymptotic normal otherwise. Zero observed events
    in importance sampling do not establish zero risk.
    """
    if n_samples < 2 or batch_size < 1 or not math.isfinite(threshold):
        raise ValueError("Require finite threshold, n_samples >= 2 and positive batch_size.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0, 1).")
    weights = None
    if proposal is None:
        inputs = sample_inputs(input_distribution, n_samples, method="mc", seed=seed)
    else:
        if not isinstance(input_distribution, Distribution):
            raise ValueError("Importance sampling requires a joint Gaussian target.")
        target = _gaussian(input_distribution)
        sampling = _gaussian(proposal)
        if (
            target.event_shape != sampling.event_shape
            or target.loc.dtype != sampling.loc.dtype
            or target.loc.device != sampling.loc.device
        ):
            raise ValueError("Target and proposal must match dimension, dtype and device.")
        inputs = sample_inputs(sampling, n_samples, method="mc", seed=seed)
        log_weights = target.log_prob(inputs).double() - sampling.log_prob(inputs).double()
        weights = log_weights.exp()
        if not torch.isfinite(weights).all() or not (weights > 0).any():
            raise ValueError("Importance weights are numerically invalid.")
    event = _event_values(
        model, inputs, threshold, upper, output_index, batch_size, predictive, observation_noise
    )
    samples = event if weights is None else event * weights
    probability = samples.mean()
    se = samples.std(unbiased=True) / math.sqrt(n_samples)
    z = torch.special.ndtri(probability.new_tensor((1 + confidence_level) / 2))
    if weights is None and not predictive:
        denominator = 1 + z.square() / n_samples
        center = (probability + z.square() / (2 * n_samples)) / denominator
        half = (
            z
            * (probability * (1 - probability) / n_samples + z.square() / (4 * n_samples**2)).sqrt()
            / denominator
        )
        interval = torch.stack((center - half, center + half)).clamp(0, 1)
    elif not (samples > 0).any() or (weights is None and se == 0):
        interval = probability.new_tensor([0.0, 1.0])
    else:
        interval = torch.stack((probability - z * se, probability + z * se)).clamp(0, 1)
    ess = probability.new_tensor(n_samples)
    if weights is not None:
        scaled = weights / weights.max()
        ess = scaled.sum().square() / scaled.square().sum()
    if not torch.isfinite(probability + se):
        raise ValueError("Risk estimate is numerically invalid.")
    return RiskResult(probability, se, interval, ess, n_samples, confidence_level)
