"""Sample-based propagation of input uncertainty through a scalar response."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from torch import Tensor
from torch.distributions import Distribution, Independent, MultivariateNormal, Normal, Uniform


@dataclass(frozen=True)
class PropagationResult:
    """Empirical input and optional conditional predictive moments and quantiles."""

    mean: Tensor
    variance: Tensor
    inputs: Tensor
    values: Tensor
    conditional_variance: Tensor | None = None
    input_variance: Tensor | None = None
    quantile_levels: Tensor | None = None
    quantiles: Tensor | None = None
    observation_noise: bool = False
    weights: Tensor | None = None


def _unit_samples(n: int, d: int, reference: Tensor, method: str, seed: int | None) -> Tensor:
    if method == "qmc":
        engine = torch.quasirandom.SobolEngine(d, scramble=True, seed=seed)
        if n & (n - 1):
            raise ValueError("QMC sample count must be a power of two.")
        return engine.draw_base2(n.bit_length() - 1, dtype=reference.dtype).to(reference.device)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=reference.device).manual_seed(seed)
    return torch.rand(n, d, dtype=reference.dtype, device=reference.device, generator=generator)


def _inverse(distribution: Distribution, u: Tensor) -> Tensor:
    if isinstance(distribution, Normal):
        eps = torch.finfo(u.dtype).eps
        u = u.clamp(min=eps, max=1 - eps)
    return distribution.icdf(u)


def sample_inputs(
    input_distribution: Distribution | Sequence[Distribution],
    n_samples: int = 4096,
    *,
    method: str = "qmc",
    seed: int | None = None,
) -> Tensor:
    """Draw [n, d] input samples from explicitly specified probability laws.

    Supported laws are scalar Normal/Uniform marginals, independent vectors
    of those marginals, sequences of scalar marginals and unbatched
    MultivariateNormal. No bounds or distribution are inferred from a model.
    """
    if n_samples < 2:
        raise ValueError("n_samples must be at least two.")
    if method not in {"mc", "qmc"}:
        raise ValueError("method must be 'mc' or 'qmc'.")
    if isinstance(input_distribution, MultivariateNormal):
        law = input_distribution
        if law.batch_shape:
            raise ValueError("Batched multivariate input laws are not supported.")
        u = _unit_samples(n_samples, law.event_shape[0], law.loc, method, seed)
        standard = Normal(torch.zeros_like(law.loc), torch.ones_like(law.loc))
        return law.loc + _inverse(standard, u) @ law.scale_tril.mT
    if isinstance(input_distribution, Independent):
        law = input_distribution.base_dist
        if (
            not isinstance(law, (Normal, Uniform))
            or len(law.batch_shape) != 1
            or input_distribution.reinterpreted_batch_ndims != 1
        ):
            raise ValueError("Expected an independent vector of Normal or Uniform marginals.")
        u = _unit_samples(n_samples, law.batch_shape[0], law.mean, method, seed)
        return _inverse(law, u)
    laws = (
        [input_distribution]
        if isinstance(input_distribution, Distribution)
        else list(input_distribution)
    )
    if not laws or any(
        not isinstance(law, (Normal, Uniform)) or law.batch_shape or law.event_shape for law in laws
    ):
        raise ValueError("Expected scalar Normal or Uniform marginals.")
    reference = laws[0].mean
    if any(
        law.mean.dtype != reference.dtype or law.mean.device != reference.device for law in laws
    ):
        raise ValueError("Input marginals must share dtype and device.")
    u = _unit_samples(n_samples, len(laws), reference, method, seed)
    return torch.stack([_inverse(law, u[:, i]) for i, law in enumerate(laws)], dim=-1)


def _scalar_response(y: Tensor, n: int, output_index: int | None) -> Tensor:
    if not isinstance(y, Tensor):
        raise ValueError("Model must return a Tensor.")
    if y.ndim == 2 and y.shape[0] == n:
        if output_index is None and y.shape[1] == 1:
            y = y[:, 0]
        elif output_index is not None and 0 <= output_index < y.shape[1]:
            y = y[:, output_index]
        else:
            raise ValueError("Select a valid scalar output_index.")
    elif y.ndim == 1 and output_index not in (None, 0):
        raise ValueError("Select a valid scalar output_index.")
    if y.shape != (n,) or not y.is_floating_point():
        raise ValueError("Expected one floating-point response per input.")
    if not torch.isfinite(y).all():
        raise ValueError("Model response must be finite.")
    return y


def propagate_uncertainty(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution] | Tensor,
    n_samples: int = 4096,
    *,
    method: str = "qmc",
    seed: int | None = None,
    output_index: int | None = None,
    batch_size: int = 256,
    include_model_uncertainty: bool = False,
    observation_noise: bool = False,
    quantile_levels: Sequence[float] | None = None,
    weights: Tensor | None = None,
) -> PropagationResult:
    """Propagate input variation through a callable or a BoTorch posterior mean.

    Explicit input tensors represent equally weighted joint scenarios and are
    used without resampling; n_samples, method and seed then do not apply.
    Optional nonnegative weights on explicit scenarios are normalized to one.
    Weighted deterministic quantiles invert the empirical CDF; unweighted
    quantiles retain the existing interpolated sample convention.
    Variance is the population variance of the evaluated scenarios (ddof=0),
    not an unbiased estimator of the population moment. By default only
    variation of the conditional mean is included. With model uncertainty,
    variance also includes the expected conditional posterior variance.
    Predictive quantiles use the Gaussian marginal mixture CDF, not joint paths.
    """
    if isinstance(model, Model) and model.training:
        raise ValueError("Set the fitted model to evaluation mode before propagation.")
    if weights is not None and not isinstance(input_distribution, Tensor):
        raise ValueError("weights require explicit input samples.")
    if observation_noise and not include_model_uncertainty:
        raise ValueError("observation_noise requires include_model_uncertainty.")
    if include_model_uncertainty and not isinstance(model, Model):
        raise ValueError("Model uncertainty requires a BoTorch Model.")
    if quantile_levels is not None and (
        not quantile_levels or any(not 0 < level < 1 for level in quantile_levels)
    ):
        raise ValueError("Quantile levels must be a nonempty sequence in (0, 1).")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    inputs = (
        input_distribution
        if isinstance(input_distribution, Tensor)
        else sample_inputs(input_distribution, n_samples, method=method, seed=seed)
    )
    if (
        inputs.ndim != 2
        or inputs.shape[0] < 2
        or inputs.shape[1] < 1
        or not inputs.is_floating_point()
        or not torch.isfinite(inputs).all()
    ):
        raise ValueError("Expected finite floating-point inputs of shape [n >= 2, d >= 1].")
    if weights is not None and (
        weights.shape != (len(inputs),)
        or not weights.is_floating_point()
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or not (weights > 0).any()
    ):
        raise ValueError("Expected finite nonnegative weights of shape [n] with positive mass.")
    values = []
    variances = []
    with torch.no_grad():
        for x in inputs.split(batch_size):
            if isinstance(model, Model):
                if include_model_uncertainty:
                    posterior = model.posterior(
                        x.unsqueeze(-2), observation_noise=observation_noise
                    )
                    if posterior.mean.ndim != 3 or posterior.mean.shape[:2] != (len(x), 1):
                        raise ValueError("Expected an unbatched scalar-response posterior.")
                    y = posterior.mean.squeeze(-2)
                    v = _scalar_response(posterior.variance.squeeze(-2), len(x), output_index)
                    if (v < 0).any():
                        raise ValueError("Posterior variance must be nonnegative.")
                    if quantile_levels is not None and type(posterior) is not GPyTorchPosterior:
                        raise ValueError("Predictive quantiles require a Gaussian posterior.")
                    variances.append(v)
                else:
                    y = model.posterior(x, observation_noise=False).mean
            else:
                y = model(x)
            values.append(_scalar_response(y, len(x), output_index))
    response = torch.cat(values)
    normalized = None
    if weights is not None:
        normalized = (weights.detach() / weights.max()).to(response)
        normalized = normalized / normalized.sum()
        if not torch.isfinite(normalized).all():
            raise ValueError("Weights must be representable in the response dtype.")
    mean = response.mean() if normalized is None else (normalized * response).sum()
    input_variance = (
        response.var(unbiased=False)
        if normalized is None
        else (normalized * (response - mean).square()).sum()
    )
    conditional_variance = response.new_zeros(())
    if variances:
        marginal = torch.cat(variances)
        conditional_variance = (
            marginal.mean() if normalized is None else (normalized * marginal).sum()
        )
    levels = None
    quantiles = None
    if quantile_levels is not None:
        levels = response.new_tensor(quantile_levels)
        if not ((levels > 0) & (levels < 1)).all():
            raise ValueError("Quantile levels must remain in (0, 1) in the response dtype.")
        if variances:
            quantiles = _gaussian_mixture_quantiles(response, marginal, levels, normalized)
        elif normalized is None:
            quantiles = torch.quantile(response, levels)
        else:
            sorted_response, order = response.sort()
            cdf = normalized[order].cumsum(dim=0).clamp(max=1)
            cdf[-1] = 1
            quantiles = sorted_response[torch.searchsorted(cdf, levels)]
    return PropagationResult(
        mean=mean,
        variance=input_variance + conditional_variance,
        inputs=inputs,
        values=response,
        conditional_variance=conditional_variance,
        input_variance=input_variance,
        quantile_levels=levels,
        quantiles=quantiles,
        observation_noise=observation_noise,
        weights=normalized,
    )


def _gaussian_mixture_quantiles(
    mean: Tensor, variance: Tensor, levels: Tensor, weights: Tensor | None = None
) -> Tensor:
    """Invert a weighted mixture of Gaussian marginals and point masses."""
    std = variance.sqrt()
    z = torch.special.ndtri(levels)
    component_quantiles = mean[:, None] + std[:, None] * z
    lower = component_quantiles.amin(dim=0)
    upper = component_quantiles.amax(dim=0)
    positive = std > 0
    safe_std = torch.where(positive, std, torch.ones_like(std))
    for _ in range(64):
        mid = lower * 0.5 + upper * 0.5
        cdf = torch.special.ndtr((mid - mean[:, None]) / safe_std[:, None])
        cdf = torch.where(positive[:, None], cdf, mid >= mean[:, None])
        mixture_cdf = cdf.mean(dim=0) if weights is None else (weights[:, None] * cdf).sum(dim=0)
        below = mixture_cdf < levels
        lower = torch.where(below, mid, lower)
        upper = torch.where(below, upper, mid)
    return upper
