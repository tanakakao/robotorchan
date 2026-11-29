"""Estimate log individual measurement variance from independent replicates."""

import torch
from torch import Tensor

from robotorchan.temporal.replicates import TemporalReplicateData


def replicate_log_variance_data(
    data: TemporalReplicateData, *, output_index: int = 0
) -> tuple[Tensor, Tensor, Tensor]:
    """Bias-correct log sample variances under Gaussian replicate errors.

    For degrees of freedom d=n-1, log(s²) has bias digamma(d/2)-log(d/2)
    and variance trigamma(d/2). Singletons and zero sample variances are
    excluded, rather than interpreted as exact noise measurements.
    Outputs are suitable for a fixed-noise GP on log individual variance.
    """
    if not 0 <= output_index < data.Y.shape[-1]:
        raise ValueError("invalid output index")
    variance = data.replicate_variance[:, output_index]
    count = data.counts[:, output_index]
    known = (count >= 2) & torch.isfinite(variance) & (variance > 0)
    if not known.any():
        raise ValueError("positive sample variance from at least two replicates is required")
    half_df = (count[known].to(variance) - 1) / 2
    bias = torch.digamma(half_df) - half_df.log()
    log_variance = variance[known].log() - bias
    log_variance_noise = torch.polygamma(1, half_df)
    return data.X[known], log_variance[:, None], log_variance_noise[:, None]


def predicted_replicate_variance(
    log_noise_model, X: Tensor, *, replicate_count: int = 1
) -> Tensor:
    """Posterior expected individual or independent replicate-mean variance."""
    if type(replicate_count) is not int or replicate_count < 1:
        raise ValueError("replicate_count must be a positive integer")
    posterior = log_noise_model.posterior(X)
    return (posterior.mean + 0.5 * posterior.variance).exp() / replicate_count
