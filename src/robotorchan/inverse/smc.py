"""Adaptive likelihood tempering for a fixed inverse problem."""

from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.inverse.posterior import InversePosterior
from robotorchan.inverse.problem import _check_tensor


@dataclass(frozen=True, eq=False)
class TemperedSMCResult:
    """Final physical particles and weights, with pre-resampling stage diagnostics.

    temperatures starts after beta=0 and ends at 1. Each row of stage_weights
    corresponds to the population before any resampling at that temperature.
    acceptance_rates has one entry per resampled stage, in temperature order.
    evaluations counts individual forward inputs, excluding out-of-box proposals.
    """

    particles: Tensor
    weights: Tensor
    temperatures: Tensor
    stage_weights: Tensor
    effective_sample_size: Tensor
    resampled: Tensor
    acceptance_rates: Tensor
    evaluations: int
    seed: int


def _next_temperature(scores: Tensor, beta: float, fraction: float) -> tuple[float, Tensor]:
    # Each stage starts with equal weights. Zero likelihood particles lose
    # all weight for any positive increment, so use the surviving count.
    finite = torch.isfinite(scores)
    if not finite.any():
        raise RuntimeError("No particles have finite likelihood inside the parameter bounds.")
    target = fraction * int(finite.sum().item())
    centered = scores - scores.max()

    def weights_at(next_beta: float) -> Tensor:
        return torch.softmax((next_beta - beta) * centered, dim=0)

    weights = weights_at(1.0)
    if weights.square().sum().reciprocal() >= target:
        return 1.0, weights

    low, high = beta, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        if mid in (low, high):
            break
        if weights_at(mid).square().sum().reciprocal() >= target:
            low = mid
        else:
            high = mid
    if low == beta:
        raise RuntimeError("Temperature failed to advance. Check likelihood scaling.")
    return low, weights_at(low)


@torch.no_grad()
def sample_inverse_smc(
    posterior: InversePosterior,
    *,
    seed: int,
    num_particles: int = 1024,
    ess_fraction: float = 0.8,
    move_steps: int = 2,
    max_stages: int = 100,
) -> TemperedSMCResult:
    """Sample the physical posterior by adaptive resample-move SMC on CPU.

    Draw directly from the torch prior. The forward model must deterministically
    support batches of physical parameters. A transform for raw-coordinate
    samplers is unused. Intermediate stages use multinomial resampling and
    independence Metropolis proposals from the prior. At beta=1 keep the
    weighted population unless hard exclusions require resampling.

    Use the returned weights for summaries. No evidence estimate is provided.
    The seed scopes torch CPU randomness, including distribution.sample().
    """
    y = posterior.problem.observed
    if y.device.type != "cpu" or y.dtype not in (torch.float32, torch.float64):
        raise ValueError("SMC requires CPU float32 or float64 observations.")
    if (
        type(seed) is not int
        or not 0 <= seed < 2**63
        or type(num_particles) is not int
        or num_particles < 2
        or type(move_steps) is not int
        or move_steps < 1
        or type(max_stages) is not int
        or max_stages < 1
        or not 0 < ess_fraction < 1
    ):
        raise ValueError("Invalid SMC configuration.")

    evaluations = 0

    def draw() -> tuple[Tensor, Tensor]:
        nonlocal evaluations
        points = posterior.prior.sample((num_particles,))
        _check_tensor("prior samples", points, y)
        if (
            points.shape != (num_particles, posterior.problem.parameter_dim)
            or not torch.isfinite(points).all()
        ):
            raise ValueError("Expected finite physical prior samples [particles, parameters].")
        bounds = posterior.problem.bounds
        if bounds is None:
            evaluations += num_particles
            return points, posterior.log_likelihood(points).double()
        valid = ((points >= bounds[0]) & (points <= bounds[1])).all(-1)
        scores = torch.full((num_particles,), -torch.inf, dtype=torch.double)
        if valid.any():
            evaluations += int(valid.sum().item())
            scores[valid] = posterior.log_likelihood(points[valid]).double()
        return points, scores

    temperatures, history, resampled, rates = [], [], [], []
    beta = 0.0
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        particles, scores = draw()
        for _ in range(max_stages):
            beta, weights = _next_temperature(scores, beta, ess_fraction)
            temperatures.append(beta)
            history.append(weights)
            resampled.append(beta < 1.0 or not torch.isfinite(scores).all().item())
            if resampled[-1]:
                indices = torch.multinomial(weights, num_particles, replacement=True)
                particles, scores = particles[indices], scores[indices]
                weights = torch.full_like(weights, 1.0 / num_particles)
                accepted = 0
                for _ in range(move_steps):
                    proposal, proposed = draw()
                    # The prior cancels against the independent proposal density.
                    accept = torch.rand_like(scores).log() < beta * (proposed - scores)
                    particles = torch.where(accept[:, None], proposal, particles)
                    scores = torch.where(accept, proposed, scores)
                    accepted += int(accept.sum().item())
                rates.append(accepted / (move_steps * num_particles))
            if beta == 1.0:
                break
        else:
            raise RuntimeError("Reached max_stages before temperature 1.")

    stage_weights = torch.stack(history)
    return TemperedSMCResult(
        particles=particles,
        weights=weights.to(y),
        temperatures=stage_weights.new_tensor(temperatures),
        stage_weights=stage_weights,
        effective_sample_size=stage_weights.square().sum(-1).reciprocal(),
        resampled=torch.tensor(resampled, dtype=torch.bool),
        acceptance_rates=stage_weights.new_tensor(rates),
        evaluations=evaluations,
        seed=seed,
    )
