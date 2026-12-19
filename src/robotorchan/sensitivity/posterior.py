"""Posterior distributions of Sobol sensitivity indices from coherent function draws."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor
from torch.distributions import Distribution

from robotorchan.sensitivity.sobol import (
    _independent_marginals,
    _pick_freeze,
    _sobol_design,
    _sobol_estimates,
)


@dataclass(frozen=True)
class PosteriorSobolResult:
    """Pathwise Sobol estimates and uncertainty summaries.

    Samples and integration SEs have shape [n_paths, d], intervals [2, d],
    and means and standard deviations [d]. Interval endpoints are ordered
    lower, upper. Variance samples have shape [n_paths].
    """

    first_order_samples: Tensor
    total_order_samples: Tensor
    variance_samples: Tensor
    first_order_mean: Tensor
    total_order_mean: Tensor
    first_order_std: Tensor
    total_order_std: Tensor
    first_order_interval: Tensor
    total_order_interval: Tensor
    first_order_integration_se: Tensor
    total_order_integration_se: Tensor
    credible_level: float
    n_samples: int
    n_paths: int
    n_replicates: int
    n_joint_points: int

    @property
    def first_order_posterior_mc_se(self) -> Tensor:
        """MC standard error of the posterior mean, conditional on the designs."""
        return self.first_order_std / math.sqrt(self.n_paths)

    @property
    def total_order_posterior_mc_se(self) -> Tensor:
        """MC standard error of the posterior mean, conditional on the designs."""
        return self.total_order_std / math.sqrt(self.n_paths)


def posterior_sobol_indices(
    model: Model,
    input_distribution: Distribution | Sequence[Distribution],
    n_samples: int = 64,
    *,
    n_paths: int = 128,
    n_replicates: int = 4,
    credible_level: float = 0.95,
    method: str = "qmc",
    seed: int | None = None,
    output_index: int | None = None,
    max_joint_points: int = 2048,
) -> PosteriorSobolResult:
    """Estimate latent-function Sobol distributions under a fitted model.

    Each path is sampled jointly at all distinct points of all independently
    randomized pick-freeze designs. No pointwise or chunkwise sampling is used.
    Replicate estimates are averaged along each path; their standard error
    measures input integration variability conditional on that path. Posterior
    intervals summarize these finite-design path averages, not exact indices;
    integration bias and residual numerical error are not removed.

    This reference implementation requires an unbatched joint posterior.
    For multiple outputs, sample the full posterior and select the response.
    The conservative pre-deduplication budget counts scalar output values.
    Explicit seeds preserve CPU and the selected CUDA RNG state.
    """
    if not isinstance(model, Model) or model.training:
        raise ValueError("Expected a fitted BoTorch Model in evaluation mode.")
    if n_samples < 2 or n_paths < 2 or n_replicates < 2:
        raise ValueError("At least two samples, paths and replicates are required.")
    if not 0 < credible_level < 1:
        raise ValueError("credible_level must be in (0, 1).")
    if max_joint_points < 1:
        raise ValueError("max_joint_points must be positive.")
    marginals = _independent_marginals(input_distribution)
    d = len(marginals)
    n_points = n_replicates * n_samples * (d + 2)
    n_outputs = model.num_outputs
    if output_index is None and n_outputs != 1:
        raise ValueError("Select a valid scalar output_index.")
    if output_index is not None and not 0 <= output_index < n_outputs:
        raise ValueError("Select a valid scalar output_index.")
    if n_points * n_outputs > max_joint_points:
        raise ValueError("Joint design exceeds max_joint_points; reduce samples or replicates.")
    selected = 0 if output_index is None else output_index

    reference = marginals[0].mean
    if reference.dtype not in (torch.float32, torch.float64):
        raise ValueError("Posterior sensitivity requires float32 or float64 input laws.")
    if seed is not None and reference.device.type not in {"cpu", "cuda"}:
        raise ValueError("Seeded posterior sensitivity supports CPU and CUDA devices.")
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    seeds = torch.randint(0, 2**31, (n_replicates + 1,), generator=generator).tolist()
    designs = []
    for design_seed in seeds[:-1]:
        a, b = _sobol_design(marginals, n_samples, method, design_seed)
        designs.extend([a, b, *(_pick_freeze(a, b, i) for i in range(d))])
    inputs, inverse = torch.unique(torch.cat(designs), dim=0, return_inverse=True)
    with torch.no_grad():
        # Request the full posterior: a one-element output_indices list can fail
        # for native independent multi-output GP models.
        posterior = model.posterior(inputs, observation_noise=False)
        if posterior.mean.shape != (len(inputs), n_outputs):
            raise ValueError("Expected an unbatched joint posterior with the model's outputs.")
        if seed is None:
            draws = posterior.rsample(torch.Size([n_paths]))
        else:
            devices = [inputs.device.index] if inputs.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(seeds[-1])
                if inputs.is_cuda:
                    with torch.cuda.device(inputs.device):
                        torch.cuda.manual_seed(seeds[-1])
                draws = posterior.rsample(torch.Size([n_paths]))
        if draws.shape != (n_paths, len(inputs), n_outputs):
            raise ValueError("Expected joint posterior samples of shape [paths, q, outputs].")
        draws = draws[..., selected]
        if not torch.isfinite(draws).all():
            raise ValueError("Selected posterior samples must be finite.")
        values = draws[:, inverse].reshape(n_paths, n_replicates, d + 2, n_samples)
        first, total, variance = _sobol_estimates(
            values[:, :, 0], values[:, :, 1], values[:, :, 2:]
        )
        first_samples = first.mean(dim=1)
        total_samples = total.mean(dim=1)
        alpha = (1 - credible_level) / 2
        levels = draws.new_tensor([alpha, 1 - alpha])
        if not ((levels > 0) & (levels < 1)).all():
            raise ValueError("Interval endpoints must remain in (0, 1) in the response dtype.")
        return PosteriorSobolResult(
            first_order_samples=first_samples,
            total_order_samples=total_samples,
            variance_samples=variance.mean(dim=1),
            first_order_mean=first_samples.mean(dim=0),
            total_order_mean=total_samples.mean(dim=0),
            first_order_std=first_samples.std(dim=0, unbiased=True),
            total_order_std=total_samples.std(dim=0, unbiased=True),
            first_order_interval=torch.quantile(first_samples, levels, dim=0),
            total_order_interval=torch.quantile(total_samples, levels, dim=0),
            first_order_integration_se=first.std(dim=1, unbiased=True) / math.sqrt(n_replicates),
            total_order_integration_se=total.std(dim=1, unbiased=True) / math.sqrt(n_replicates),
            credible_level=credible_level,
            n_samples=n_samples,
            n_paths=n_paths,
            n_replicates=n_replicates,
            n_joint_points=len(inputs),
        )
