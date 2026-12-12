"""Gaussian calibration likelihoods and local posterior inference.

Parameters are supplied in explicit coordinates by the caller. A prior on
physical coordinates must include the change-of-variables Jacobian if inference
is performed in transformed coordinates.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import MultivariateNormal


def gaussian_calibration_log_likelihood(
    observed: Tensor, predicted: Tensor, covariance: Tensor
) -> Tensor:
    """Marginal log likelihood with observation and discrepancy covariance.

    The covariance must be positive definite and include observation noise.
    All quantities use the same physical output units.
    """
    if observed.ndim != 1 or predicted.shape != observed.shape:
        raise ValueError("Expected matching one-dimensional observations.")
    if covariance.shape != (observed.numel(), observed.numel()):
        raise ValueError("Covariance must have shape (n, n).")
    if not torch.allclose(covariance, covariance.mT):
        raise ValueError("Covariance must be symmetric.")
    return MultivariateNormal(predicted, covariance_matrix=covariance).log_prob(observed)


@dataclass(frozen=True)
class CalibrationResult:
    """MAP estimate and optimization diagnostics."""

    mode: Tensor
    log_density: Tensor
    gradient_norm: Tensor


def fit_calibration_map(
    log_density: Callable[[Tensor], Tensor],
    initial: Tensor,
    *,
    max_iter: int = 100,
) -> CalibrationResult:
    """Optimize a differentiable scalar log posterior in unconstrained coordinates."""
    if initial.ndim != 1 or not initial.is_floating_point() or not torch.isfinite(initial).all():
        raise ValueError("Initial parameters must be a finite floating-point vector.")
    if initial.numel() == 0 or max_iter < 1:
        raise ValueError("Expected nonempty parameters and positive max_iter.")
    theta = initial.detach().clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([theta], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = -log_density(theta)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("Log density must be a finite scalar.")
        theta.grad = torch.autograd.grad(loss, theta)[0]
        return loss

    optimizer.step(closure)
    value = -closure()
    return CalibrationResult(theta.detach().clone(), value.detach(), theta.grad.norm().detach())


def calibration_laplace(
    log_density: Callable[[Tensor], Tensor], mode: Tensor
) -> MultivariateNormal:
    """Local Gaussian approximation; reject non-positive-definite curvature.

    The supplied mode must be an interior stationary point. No curvature
    regularization is silently applied.
    """
    if mode.ndim != 1 or mode.numel() == 0:
        raise ValueError("Expected a nonempty parameter vector.")
    precision = torch.autograd.functional.hessian(lambda t: -log_density(t), mode)
    precision = (precision + precision.mT) / 2
    if not torch.isfinite(precision).all():
        raise ValueError("Posterior curvature is not finite.")
    _, info = torch.linalg.cholesky_ex(precision)
    if info.item() != 0:
        raise ValueError("Posterior curvature is not positive definite.")
    return MultivariateNormal(mode.detach(), precision_matrix=precision.detach())


@dataclass(frozen=True)
class CalibrationMCMCResult:
    """Retained draws and acceptance rates, indexed by independent chain."""

    samples: Tensor
    acceptance_rate: Tensor


@torch.no_grad()
def sample_calibration_mcmc(
    log_density: Callable[[Tensor], Tensor],
    initial: Tensor,
    *,
    num_samples: int = 1000,
    warmup: int = 500,
    proposal_scale: float = 0.2,
    generator: torch.Generator | None = None,
) -> CalibrationMCMCResult:
    """Random-walk Metropolis with a symmetric Gaussian proposal.

    Initial shape is (chains, parameters), or (parameters,) for one chain.
    Retained samples have shape (chains, num_samples, parameters).
    Negative infinite proposal densities are rejected; NaN is an error.
    """
    if initial.ndim == 1:
        initial = initial.unsqueeze(0)
    if (
        initial.ndim != 2
        or initial.numel() == 0
        or not initial.is_floating_point()
        or not torch.isfinite(initial).all()
    ):
        raise ValueError("Expected finite floating-point initial chain states.")
    if num_samples < 1 or warmup < 0 or not 0 < proposal_scale < float("inf"):
        raise ValueError("Invalid sampling configuration.")

    def evaluate(states: Tensor) -> Tensor:
        values = torch.stack([log_density(state) for state in states])
        if values.shape != states.shape[:1] or torch.isnan(values).any():
            raise ValueError("Expected scalar, non-NaN log densities.")
        if torch.isposinf(values).any():
            raise ValueError("Positive infinite log densities are unsupported.")
        return values

    state = initial.detach().clone()
    current = evaluate(state)
    if not torch.isfinite(current).all():
        raise ValueError("Initial log densities must be finite.")
    draws = []
    accepted = state.new_zeros(state.shape[0])
    for step in range(warmup + num_samples):
        noise = torch.randn(
            state.shape, dtype=state.dtype, device=state.device, generator=generator
        )
        proposal = state + proposal_scale * noise
        proposed = evaluate(proposal)
        uniform = torch.rand(
            current.shape, dtype=state.dtype, device=state.device, generator=generator
        )
        accept = uniform.log() < proposed - current
        state = torch.where(accept.unsqueeze(-1), proposal, state)
        current = torch.where(accept, proposed, current)
        if step >= warmup:
            draws.append(state.clone())
            accepted += accept
    return CalibrationMCMCResult(torch.stack(draws, dim=1), accepted / num_samples)


@dataclass(frozen=True)
class CalibrationVIResult:
    """Mean-field Gaussian posterior and stochastic ELBO history."""

    posterior: MultivariateNormal
    elbo_history: Tensor


def fit_calibration_variational(
    log_density: Callable[[Tensor], Tensor],
    initial: Tensor,
    *,
    num_steps: int = 500,
    mc_samples: int = 32,
    learning_rate: float = 0.03,
    generator: torch.Generator | None = None,
) -> CalibrationVIResult:
    """Fit a diagonal Gaussian by reparameterized reverse-KL minimization.

    The log density may be unnormalized and must be differentiable over the
    Gaussian support. ELBO values are noisy Monte Carlo estimates.
    """
    if (
        initial.ndim != 1
        or initial.numel() == 0
        or not initial.is_floating_point()
        or not torch.isfinite(initial).all()
    ):
        raise ValueError("Expected a finite floating-point parameter vector.")
    if num_steps < 1 or mc_samples < 1 or not 0 < learning_rate < float("inf"):
        raise ValueError("Invalid variational configuration.")
    loc = initial.detach().clone().requires_grad_(True)
    log_scale = torch.zeros_like(loc).requires_grad_(True)
    optimizer = torch.optim.Adam([loc, log_scale], lr=learning_rate)
    history = []
    for _ in range(num_steps):
        optimizer.zero_grad()
        noise = torch.randn(
            (mc_samples, loc.numel()),
            dtype=loc.dtype,
            device=loc.device,
            generator=generator,
        )
        samples = loc + log_scale.exp() * noise
        values = torch.stack([log_density(sample) for sample in samples])
        if values.shape != (mc_samples,) or not torch.isfinite(values).all():
            raise ValueError("Expected finite scalar log densities over variational draws.")
        # Gaussian entropy, omitting the constant d/2 * log(2*pi*e).
        elbo = values.mean() + log_scale.sum()
        gradients = torch.autograd.grad(-elbo, (loc, log_scale))
        loc.grad, log_scale.grad = gradients
        optimizer.step()
        history.append(elbo.detach())
    posterior = MultivariateNormal(
        loc.detach(), scale_tril=torch.diag(log_scale.detach().exp())
    )
    return CalibrationVIResult(posterior, torch.stack(history))
