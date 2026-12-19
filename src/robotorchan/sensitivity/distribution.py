"""Distribution- and kernel-based sensitivity from paired input-response samples."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor
from torch.distributions import Distribution

from robotorchan.sensitivity.local import _evaluate
from robotorchan.uq.propagation import sample_inputs


@dataclass(frozen=True)
class PAWNResult:
    """KS distances and summaries across occupied conditioning bins.

    Unused bin slots contain NaN distances and zero counts.
    """

    median: Tensor
    mean: Tensor
    minimum: Tensor
    maximum: Tensor
    std: Tensor
    distances: Tensor
    bin_counts: Tensor
    n_samples: int


@dataclass(frozen=True)
class HSICResult:
    """Biased HSIC and normalized centered-kernel alignment."""

    hsic: Tensor
    normalized: Tensor
    input_bandwidths: Tensor
    output_bandwidth: Tensor
    n_samples: int


def _paired_response(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution] | Tensor,
    n_samples: int,
    method: str,
    seed: int | None,
    output_index: int | None,
    batch_size: int,
    max_samples: int | None = None,
) -> tuple[Tensor, Tensor]:
    if isinstance(model, Model) and model.training:
        raise ValueError("Set the fitted model to evaluation mode before sensitivity analysis.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if isinstance(input_distribution, Tensor):
        inputs = input_distribution
    else:
        if max_samples is not None and n_samples > max_samples:
            raise ValueError("Sample count exceeds max_samples.")
        inputs = sample_inputs(input_distribution, n_samples, method=method, seed=seed)
    if (
        inputs.ndim != 2
        or inputs.shape[0] < 2
        or inputs.shape[1] < 1
        or inputs.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(inputs).all()
    ):
        raise ValueError("Expected finite float32 or float64 inputs of shape [n >= 2, d >= 1].")
    if max_samples is not None and len(inputs) > max_samples:
        raise ValueError("Sample count exceeds max_samples.")
    with torch.no_grad():
        response = torch.cat(
            [_evaluate(model, chunk, output_index) for chunk in inputs.split(batch_size)]
        )
    if response.dtype not in (torch.float32, torch.float64) or response.device != inputs.device:
        raise ValueError("Expected float32 or float64 responses on the input device.")
    return inputs.detach(), response.detach()


def pawn_indices(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution] | Tensor,
    n_samples: int = 4096,
    *,
    n_bins: int = 10,
    method: str = "qmc",
    seed: int | None = None,
    output_index: int | None = None,
    batch_size: int = 256,
) -> PAWNResult:
    """Compare unconditional and binned conditional empirical response CDFs.

    Bin edges are empirical quantiles; ties stay together and empty bins are
    skipped. Report the median (PAWN index), mean, min, max and population
    standard deviation of the Kolmogorov-Smirnov distances. These are marginal
    association measures, not variance shares or causal effects. Joint laws
    and explicit paired input samples may contain dependent coordinates.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be at least two.")
    x, y = _paired_response(
        model, input_distribution, n_samples, method, seed, output_index, batch_size
    )
    n, d = x.shape
    if n_bins > n:
        raise ValueError("n_bins must not exceed the sample count.")
    levels = torch.arange(1, n_bins, device=x.device, dtype=x.dtype) / n_bins
    sorted_y = y.sort().values.contiguous()
    cdf = torch.searchsorted(sorted_y, sorted_y, right=True).to(y.dtype) / n
    distances = y.new_full((d, n_bins), float("nan"))
    counts = torch.zeros(d, n_bins, dtype=torch.long, device=y.device)
    summaries = []
    for i in range(d):
        column = x[:, i].contiguous()
        edges = torch.quantile(column, levels).unique()
        bins = torch.bucketize(column, edges)
        scores = []
        sizes = []
        for j in range(len(edges) + 1):
            group = y[bins == j].sort().values.contiguous()
            if len(group) == 0:
                continue
            conditional_cdf = torch.searchsorted(group, sorted_y, right=True).to(y.dtype)
            scores.append((conditional_cdf / len(group) - cdf).abs().max())
            sizes.append(len(group))
        score = torch.stack(scores)
        distances[i, : len(score)] = score
        counts[i, : len(score)] = counts.new_tensor(sizes)
        summaries.append(
            torch.stack(
                [
                    score.quantile(0.5),
                    score.mean(),
                    score.min(),
                    score.max(),
                    score.std(unbiased=False),
                ]
            )
        )
    median, mean, minimum, maximum, std = torch.stack(summaries).mT
    return PAWNResult(median, mean, minimum, maximum, std, distances, counts, n)


def _centered_rbf(values: Tensor) -> tuple[Tensor, Tensor]:
    # Median of strictly positive pair distances; a constant coordinate
    # has a zero centered kernel.
    distances = torch.pdist(values.reshape(-1, 1))
    positive = distances[distances > 0]
    if len(positive) == 0:
        return values.new_zeros((len(values), len(values))), values.new_zeros(())
    bandwidth = positive.quantile(0.5)
    if not torch.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Kernel bandwidth must be positive and finite.")
    scaled = (values[:, None] - values[None, :]) / bandwidth
    kernel = torch.exp(-0.5 * scaled.square())
    centered = kernel - kernel.mean(dim=0) - kernel.mean(dim=1, keepdim=True) + kernel.mean()
    return centered, bandwidth


def hsic_indices(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution] | Tensor,
    n_samples: int = 1024,
    *,
    method: str = "qmc",
    seed: int | None = None,
    output_index: int | None = None,
    batch_size: int = 256,
    max_samples: int = 4096,
) -> HSICResult:
    """Estimate marginal dependence using centered Gaussian RBF kernels.

    Biased HSIC is the Frobenius inner product of centered kernels divided
    by n**2. The normalized statistic divides by the product of their
    Frobenius norms. Median positive pair distance selects each bandwidth.
    Constant input coordinates receive zero; constant responses are rejected.
    Quadratic memory/time in sample count; no independence-test p-values.
    """
    if max_samples < 2:
        raise ValueError("max_samples must be at least two.")
    x, y = _paired_response(
        model, input_distribution, n_samples, method, seed, output_index, batch_size, max_samples
    )
    response_kernel, response_bandwidth = _centered_rbf(y)
    response_norm = torch.linalg.vector_norm(response_kernel)
    if not torch.isfinite(response_norm) or response_norm <= 0:
        raise ValueError("HSIC requires a nonconstant finite response kernel.")
    raw, normalized, bandwidths = [], [], []
    for i in range(x.shape[1]):
        kernel, bandwidth = _centered_rbf(x[:, i])
        kernel = kernel.to(response_kernel)
        norm = torch.linalg.vector_norm(kernel)
        inner = (kernel * response_kernel).sum()
        if not torch.isfinite(norm) or not torch.isfinite(inner):
            raise ValueError("HSIC kernel estimates must be finite.")
        raw.append(inner / len(x) ** 2)
        normalized.append(inner / (norm * response_norm) if norm > 0 else inner.new_zeros(()))
        bandwidths.append(bandwidth)
    return HSICResult(
        torch.stack(raw),
        torch.stack(normalized),
        torch.stack(bandwidths),
        response_bandwidth,
        len(x),
    )
