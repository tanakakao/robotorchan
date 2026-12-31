"""Condition an inverse target on point measurements of a curve."""

import torch
from botorch.models.model import Model
from torch import Tensor
from torch.distributions import Distribution, Independent, Normal

from robotorchan.functional.data import FunctionalData
from robotorchan.inverse.posterior import InversePosterior, _retained
from robotorchan.inverse.problem import InverseProblem, _check_tensor
from robotorchan.inverse.surrogate import BoTorchForward


def make_functional_inverse_posterior(
    model: Model,
    observations: FunctionalData,
    prior: Distribution,
    *,
    channel: int | None = None,
    target_fidelities: dict[int, float] | None = None,
    noise_covariance: Tensor | None = None,
    bounds: Tensor | None = None,
    max_covariance_bytes: int | None = None,
) -> InversePosterior:
    """Marginalize one scalar coordinate GP at the observed nodes of one curve.

    Supply either per-node measurement variances in observations or a full
    [k, k] measurement covariance for the selected channel. Only retained
    rows and columns enter the target and must give positive definite noise.
    Fixed fidelity indices refer to the design before the coordinate column.
    All returned event indices refer to the compact event in grid order.
    """
    if not isinstance(observations, FunctionalData) or observations.values.size(0) != 1:
        raise ValueError("Expected one observed curve in FunctionalData.")
    channels = observations.values.size(-1)
    if channel is None and channels == 1:
        channel = 0
    if type(channel) is not int or not 0 <= channel < channels:
        raise ValueError("Select a valid response channel.")
    assert observations.mask is not None
    indices = observations.mask[0, :, channel].nonzero().flatten()
    if not indices.numel():
        raise ValueError("Selected channel must contain observed nodes.")
    grid = observations.grid
    forward = BoTorchForward(
        model, coordinate_grid=grid[indices], target_fidelities=target_fidelities
    )
    problem = InverseProblem(
        parameter_dim=model.raw_train_X.size(-1) - 1 - len(target_fidelities or {}),
        observed=observations.values[0, indices, channel],
        forward=forward,
        bounds=bounds,
    )
    variance = observations.noise_variance
    if (variance is None) == (noise_covariance is None):
        raise ValueError("Supply exactly one of noise_variance and noise_covariance.")
    if noise_covariance is not None:
        _check_tensor("noise_covariance", noise_covariance, grid)
        if noise_covariance.shape != (len(grid), len(grid)):
            raise ValueError("Expected noise_covariance over the full grid.")
        noise = _retained(noise_covariance, indices)
    else:
        assert variance is not None
        v = variance[0, indices, channel]
        if (v <= 0).any():
            raise ValueError("Observed measurement variances must be positive.")
        noise = Independent(Normal(torch.zeros_like(v), v.sqrt()), 1)
    return InversePosterior(
        problem=problem,
        prior=prior,
        noise=noise,
        marginalize_surrogate=True,
        max_covariance_bytes=max_covariance_bytes,
    )
