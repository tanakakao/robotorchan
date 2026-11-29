"""Bootstrap particle filtering with explicit transition and observation contracts."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ParticleFilterResult:
    """Weighted state particles before resampling at each observation time."""

    particles: Tensor
    weights: Tensor
    log_likelihood: Tensor
    effective_sample_size: Tensor

    @property
    def mean(self) -> Tensor:
        """Return weighted state means."""
        return (self.weights.unsqueeze(-1) * self.particles).sum(dim=-2)

    @property
    def covariance(self) -> Tensor:
        """Return weighted population state covariances."""
        centered = self.particles - self.mean.unsqueeze(-2)
        return centered.transpose(-1, -2) @ (self.weights.unsqueeze(-1) * centered)


@torch.no_grad()
def bootstrap_particle_filter(
    initial_particles: Tensor,
    observations: Tensor,
    *,
    transition: Callable[[Tensor, int, torch.Generator | None], Tensor],
    observation_log_prob: Callable[[Tensor, Tensor, int], Tensor],
    resample_threshold: float = 0.5,
    generator: torch.Generator | None = None,
) -> ParticleFilterResult:
    """Filter a discrete-time nonlinear state model using weighted particles.

    Initial particles represent the prior at observation row zero.
    transition receives particles, the previous row index and generator.
    observation_log_prob receives particles and the current observation.
    All-NaN rows skip updating; partial missingness is the callback's duty.
    Resampling is multinomial, only when ESS falls below the threshold.
    Returned particles and weights are the pre-resampling filter distribution.
    This stochastic algorithm is not a differentiable training objective.
    """
    if (
        initial_particles.ndim != 2
        or initial_particles.shape[0] < 2
        or not initial_particles.shape[1]
        or not initial_particles.is_floating_point()
        or not torch.isfinite(initial_particles).all()
    ):
        raise ValueError("initial_particles must be finite floating (particles, state_dim)")
    if (
        observations.ndim != 2
        or not len(observations)
        or not observations.shape[1]
        or observations.dtype != initial_particles.dtype
        or observations.device != initial_particles.device
        or torch.isinf(observations).any()
    ):
        raise ValueError("observations must align in dtype/device and may contain NaN")
    if not math.isfinite(resample_threshold) or not 0 <= resample_threshold <= 1:
        raise ValueError("resample_threshold must lie in [0, 1]")
    n = len(initial_particles)
    particles = initial_particles.clone()
    log_weights = particles.new_full((n,), -math.log(n))
    history, weights, ess_history = [], [], []
    log_likelihood = particles.new_zeros(())
    for i, observation in enumerate(observations):
        if i:
            particles = transition(particles, i - 1, generator)
            if (
                particles.shape != initial_particles.shape
                or particles.dtype != initial_particles.dtype
                or particles.device != initial_particles.device
                or not torch.isfinite(particles).all()
            ):
                raise ValueError("transition must return finite particles with the initial shape")
        if not torch.isnan(observation).all():
            scores = observation_log_prob(particles, observation, i)
            if (
                scores.shape != log_weights.shape
                or scores.dtype != log_weights.dtype
                or scores.device != log_weights.device
                or torch.isnan(scores).any()
                or torch.isposinf(scores).any()
            ):
                raise ValueError("observation log probabilities must be finite or -inf per particle")
            updated = log_weights + scores
            normalizer = torch.logsumexp(updated, dim=0)
            if not torch.isfinite(normalizer):
                raise RuntimeError("all particle observation weights vanished")
            log_likelihood = log_likelihood + normalizer
            log_weights = updated - normalizer
        weight = log_weights.exp()
        ess = weight.square().sum().reciprocal()
        history.append(particles.clone())
        weights.append(weight)
        ess_history.append(ess)
        if i + 1 < len(observations) and ess < resample_threshold * n:
            idx = torch.multinomial(weight, n, replacement=True, generator=generator)
            particles = particles[idx]
            log_weights = particles.new_full((n,), -math.log(n))
    return ParticleFilterResult(
        torch.stack(history), torch.stack(weights), log_likelihood, torch.stack(ess_history)
    )
