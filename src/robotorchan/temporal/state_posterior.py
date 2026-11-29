"""Joint state-space predictions, retaining dependence between query times."""

import math

import torch
from torch import Tensor

from robotorchan.temporal.kalman import KalmanResult, kalman_filter, kalman_smoother
from robotorchan.temporal.state_space import LinearStateSpace


def future_matern_moments(
    system: LinearStateSpace,
    filtered: KalmanResult,
    last_time: Tensor,
    query: Tensor,
    *,
    lengthscale: Tensor,
    variance: Tensor,
    nu: float,
) -> tuple[Tensor, Tensor]:
    """Exact future joint moments for queries of shape (..., q).

    All queries must be at or after the final filtered state. Unsorted and
    repeated query times are allowed. The state correction is low rank;
    only the requested q-by-q covariance is materialized.
    """
    dt = query - last_time
    if (dt < 0).any():
        raise ValueError("future query times cannot precede the final state")
    A = torch.matrix_exp(dt[..., None, None] * system.F)
    projection = system.H @ A
    projection = projection.squeeze(-2)
    mean = projection @ filtered.filtered_mean[-1]
    distance = (query.unsqueeze(-1) - query.unsqueeze(-2)).abs()
    r = math.sqrt(2 * nu) * distance / lengthscale
    if nu == 0.5:
        polynomial = torch.ones_like(r)
    elif nu == 1.5:
        polynomial = 1 + r
    else:
        polynomial = 1 + r + r.square() / 3
    prior = variance * polynomial * (-r).exp()
    correction = (
        projection
        @ (system.P_inf - filtered.filtered_covariance[-1])
        @ (projection.transpose(-1, -2))
    )
    covariance = prior - correction
    return mean, (covariance + covariance.transpose(-1, -2)) * 0.5


def smoothed_query_moments(
    system: LinearStateSpace,
    times: Tensor,
    centered_y: Tensor,
    noise: Tensor,
    query: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact joint latent posterior for one query vector, including past times.

    Merge observations and unobserved query rows into a sorted time axis.
    RTS smoothing yields the marginal states; products of backward gains
    yield the cross-state covariances. Original query order is restored.
    """
    n, q = len(times), len(query)
    order = torch.argsort(torch.cat((times, query)), stable=True)
    combined_times = torch.cat((times, query))[order]
    observations = torch.cat((centered_y, query.new_full((q,), float("nan"))))[order]
    noises = torch.cat((noise.expand_as(times), query.new_ones(q)))[order]
    result = kalman_filter(system, combined_times, observations, noises, allow_repeated_times=True)
    means, covariances = kalman_smoother(result)
    positions = torch.argsort(order)[n:]
    sorted_positions, permutation = positions.sort()
    inverse = permutation.argsort()
    h = system.H.squeeze(0)
    cross = result.filtered_covariance[:-1] @ result.transitions[1:].transpose(-1, -2)
    gains = torch.linalg.solve(result.predicted_covariance[1:], cross.transpose(-1, -2))
    gains = gains.transpose(-1, -2)
    indices = sorted_positions.tolist()
    columns = []
    for j, end in enumerate(indices):
        state_cross = covariances[end]
        entries = [h @ state_cross @ h]
        cursor = end
        for start in reversed(indices[:j]):
            for k in range(cursor - 1, start - 1, -1):
                state_cross = gains[k] @ state_cross
            entries.append(h @ state_cross @ h)
            cursor = start
        columns.append(torch.stack(entries[::-1]))
    upper = torch.stack(
        [torch.nn.functional.pad(column, (0, q - len(column))) for column in columns], dim=-1
    )
    covariance = upper + upper.T - torch.diag(upper.diagonal())
    mean = means[sorted_positions] @ h
    return mean[inverse], covariance[inverse][:, inverse]
