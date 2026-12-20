"""Connect external simulators and calibrated physics to general Bayesian design."""

from collections.abc import Callable

import torch
from torch import Tensor
from torch.distributions import Distribution, MultivariateNormal

from robotorchan.physics.calibration import GaussianCalibration


def make_simulation_likelihood(
    observation_model: Callable[[Tensor, Tensor], Distribution],
) -> Callable[[Tensor, Tensor], Distribution]:
    """Lift a single-design, single-parameter likelihood to BED batch axes.

    The callback receives (q, d) and (p,) and returns an unbatched joint
    MultivariateNormal. Its event may contain multiple sensors or time steps
    flattened in a consistent order. The callback must be deterministic.
    Non-differentiable external solvers require derivative-free optimization.
    """

    def likelihood(X: Tensor, particles: Tensor) -> Distribution:
        q, d = X.shape[-2:]
        means = []
        factors = []
        for design in X.reshape(-1, q, d):
            for theta in particles.to(X):
                dist = observation_model(design, theta)
                if not isinstance(dist, MultivariateNormal) or dist.batch_shape:
                    raise ValueError("Expected an unbatched joint MultivariateNormal.")
                means.append(dist.loc)
                factors.append(dist.scale_tril)
        event = means[0].shape[-1]
        batch = (*X.shape[:-2], particles.shape[0])
        return MultivariateNormal(
            torch.stack(means).reshape(*batch, event),
            scale_tril=torch.stack(factors).reshape(*batch, event, event),
        )

    return likelihood


def make_calibration_likelihood(
    calibration: GaussianCalibration,
    observation_variance: float,
    *,
    jitter: float = 1e-8,
) -> Callable[[Tensor, Tensor], Distribution]:
    """Use the existing conditional discrepancy model with general EIG or EVSI.

    New independent measurement noise is added to the conditional latent
    covariance. Parameter particles must use calibration inference coordinates.
    """
    if not 0 < observation_variance < float("inf") or not 0 < jitter < float("inf"):
        raise ValueError("Expected positive finite observation variance and jitter.")

    def observation_model(X: Tensor, theta: Tensor) -> Distribution:
        posterior = calibration.conditional_prediction(X, theta, jitter=jitter)
        noise = observation_variance * torch.eye(X.shape[-2], dtype=X.dtype, device=X.device)
        return MultivariateNormal(
            posterior.mean, covariance_matrix=posterior.covariance_matrix + noise
        )

    return make_simulation_likelihood(observation_model)


def sample_gaussian_observations(distribution: Distribution, base: Tensor) -> Tensor:
    """Draw joint observations with fixed standard normals (h, event_size)."""
    if not isinstance(distribution, MultivariateNormal):
        raise ValueError("Expected MultivariateNormal.")
    if base.shape != (distribution.batch_shape[-1], distribution.event_shape[0]):
        raise ValueError("Expected base samples (particles, event_size).")
    return distribution.loc + (distribution.scale_tril @ base.unsqueeze(-1)).squeeze(-1)
