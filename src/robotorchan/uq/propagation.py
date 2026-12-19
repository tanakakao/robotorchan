"""Sample-based propagation of input uncertainty through a scalar response."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor
from torch.distributions import Distribution, Independent, MultivariateNormal, Normal, Uniform


@dataclass(frozen=True)
class PropagationResult:
    """Empirical moments of a deterministic response or posterior mean."""

    mean: Tensor
    variance: Tensor
    inputs: Tensor
    values: Tensor


def _unit_samples(
    n: int, d: int, reference: Tensor, method: str, seed: int | None
) -> Tensor:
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
        not isinstance(law, (Normal, Uniform)) or law.batch_shape or law.event_shape
        for law in laws
    ):
        raise ValueError("Expected scalar Normal or Uniform marginals.")
    reference = laws[0].mean
    if any(
        law.mean.dtype != reference.dtype or law.mean.device != reference.device
        for law in laws
    ):
        raise ValueError("Input marginals must share dtype and device.")
    u = _unit_samples(n_samples, len(laws), reference, method, seed)
    return torch.stack([_inverse(law, u[:, i]) for i, law in enumerate(laws)], dim=-1)


def propagate_uncertainty(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution] | Tensor,
    n_samples: int = 4096,
    *,
    method: str = "qmc",
    seed: int | None = None,
    output_index: int | None = None,
    batch_size: int = 256,
) -> PropagationResult:
    """Propagate input variation through a callable or a BoTorch posterior mean.

    Explicit input tensors represent equally weighted joint scenarios and are
    used without resampling; n_samples, method and seed then do not apply.
    Variance is the population variance of the evaluated scenarios (ddof=0),
    not posterior variance or an unbiased estimator of the population moment.
    """
    if isinstance(model, Model) and model.training:
        raise ValueError("Set the fitted model to evaluation mode before propagation.")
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
    values = []
    with torch.no_grad():
        for x in inputs.split(batch_size):
            if isinstance(model, Model):
                y = model.posterior(x, observation_noise=False).mean
            else:
                y = model(x)
            if not isinstance(y, Tensor):
                raise ValueError("Model must return a Tensor.")
            if y.ndim == 2 and y.shape[0] == x.shape[0]:
                if output_index is None and y.shape[1] == 1:
                    y = y[:, 0]
                elif output_index is not None and 0 <= output_index < y.shape[1]:
                    y = y[:, output_index]
                else:
                    raise ValueError("Select a valid scalar output_index.")
            elif y.ndim == 1 and output_index not in (None, 0):
                raise ValueError("Select a valid scalar output_index.")
            if y.shape != (x.shape[0],) or not y.is_floating_point():
                raise ValueError("Expected one floating-point response per input.")
            if not torch.isfinite(y).all():
                raise ValueError("Model response must be finite.")
            values.append(y)
    response = torch.cat(values)
    return PropagationResult(
        mean=response.mean(),
        variance=response.var(unbiased=False),
        inputs=inputs,
        values=response,
    )
