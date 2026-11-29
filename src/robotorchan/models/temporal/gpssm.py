"""Conditional GP transition model with a marginal-GP particle approximation."""

import math

import torch
from botorch.models.model import Model
from torch import Tensor

from robotorchan.temporal.particle_filter import ParticleFilterResult, bootstrap_particle_filter


class GPStateSpaceModel(torch.nn.Module):
    """Discrete-time GP transition with a known linear observation model.

    The supplied GP is trained on state transitions (state, control) -> next
    state. Its output count equals state dimension. At each step independent
    particles sample the transition's marginal predictive distributions.
    This is an assumed Markov approximation, not a shared-function GPSSM
    posterior. It does not learn unobserved states or GP parameters jointly.
    Process noise is explicit and the GP posterior is latent (noise=False).
    """

    def __init__(
        self,
        transition_model: Model,
        observation_matrix: Tensor,
        observation_variance: Tensor,
        process_variance: Tensor,
    ) -> None:
        super().__init__()
        if observation_matrix.ndim != 2 or not all(observation_matrix.shape):
            raise ValueError("observation_matrix must have shape (observations, state_dim)")
        obs_dim, state_dim = observation_matrix.shape
        if transition_model.num_outputs != state_dim:
            raise ValueError("transition output dimension must equal state dimension")
        if transition_model.batch_shape != torch.Size():
            raise ValueError("transition model must have empty model batch shape")
        if not observation_matrix.is_floating_point():
            raise ValueError("observation matrix must have floating dtype")
        if observation_variance.shape != (obs_dim,) or process_variance.shape != (state_dim,):
            raise ValueError("noise vectors must align with observation and state dimensions")
        for tensor in (observation_matrix, observation_variance, process_variance):
            if (
                tensor.dtype != observation_matrix.dtype
                or tensor.device != observation_matrix.device
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError("state-space tensors must be finite with common dtype/device")
        if (observation_variance <= 0).any() or (process_variance < 0).any():
            raise ValueError("observation noise must be positive and process noise nonnegative")
        self.transition_model = transition_model
        self.register_buffer("observation_matrix", observation_matrix.detach().clone())
        self.register_buffer("observation_variance", observation_variance.detach().clone())
        self.register_buffer("process_variance", process_variance.detach().clone())

    @torch.no_grad()
    def transition(
        self,
        particles: Tensor,
        control: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample marginal GP transitions plus independent process noise.

        A particle is a t-batch with q=1. Output marginal variances are used,
        so correlated multi-output transitions are approximated diagonally.
        """
        if particles.ndim != 2 or particles.shape[-1] != self.process_variance.numel():
            raise ValueError("particles must have shape (particles, state_dim)")
        X = particles
        if control is not None:
            if (
                control.ndim != 1
                or control.dtype != particles.dtype
                or control.device != particles.device
                or not torch.isfinite(control).all()
            ):
                raise ValueError("control must be a finite vector matching particle dtype/device")
            X = torch.cat((particles, control.expand(len(particles), -1)), dim=-1)
        posterior = self.transition_model.posterior(X.unsqueeze(-2))
        mean = posterior.mean.squeeze(-2)
        variance = posterior.variance.squeeze(-2)
        if mean.shape != particles.shape or variance.shape != particles.shape:
            raise ValueError("transition posterior must return one state vector per particle")
        total_variance = variance.clamp_min(0) + self.process_variance
        draw = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        return mean + total_variance.sqrt() * draw

    def filter(
        self,
        initial_particles: Tensor,
        observations: Tensor,
        *,
        controls: Tensor | None = None,
        resample_threshold: float = 0.5,
        generator: torch.Generator | None = None,
    ) -> ParticleFilterResult:
        """Filter using a known linear observation map and Gaussian noise.

        controls[i] is applied from observation row i to row i+1.
        Partial missing observations are marginalized by selecting observed
        channels. No future observation enters the transition.
        """
        if observations.ndim != 2 or observations.shape[-1] != len(self.observation_variance):
            raise ValueError("observation dimension does not match the observation model")
        state_dim = len(self.process_variance)
        if initial_particles.ndim != 2 or initial_particles.shape[-1] != state_dim:
            raise ValueError("initial particles do not match the state dimension")
        if (
            initial_particles.dtype != self.observation_matrix.dtype
            or initial_particles.device != self.observation_matrix.device
        ):
            raise ValueError("initial particles must match observation model dtype/device")
        if controls is not None and (
            controls.ndim != 2
            or len(controls) != len(observations) - 1
            or controls.dtype != initial_particles.dtype
            or controls.device != initial_particles.device
            or not torch.isfinite(controls).all()
        ):
            raise ValueError("controls must be finite (n-1, control_dim) on the particle device")

        def transition(particles, i, rng):
            control = None if controls is None else controls[i]
            return self.transition(particles, control, generator=rng)

        def log_prob(particles, observation, _i):
            known = torch.isfinite(observation)
            residual = observation[known] - particles @ self.observation_matrix[known].T
            noise = self.observation_variance[known]
            terms = math.log(2 * math.pi) + noise.log() + residual.square() / noise
            return -0.5 * terms.sum(dim=-1)

        return bootstrap_particle_filter(
            initial_particles,
            observations,
            transition=transition,
            observation_log_prob=log_prob,
            resample_threshold=resample_threshold,
            generator=generator,
        )
