"""Gaussian calibration likelihoods and local posterior inference.

Parameters are supplied in explicit coordinates by the caller. A prior on
physical coordinates must include the change-of-variables Jacobian if inference
is performed in transformed coordinates.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor
from torch.distributions import MultivariateNormal

from robotorchan.physics.constrained_gaussian import repair_gaussian_covariance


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
    posterior = MultivariateNormal(loc.detach(), scale_tril=torch.diag(log_scale.detach().exp()))
    return CalibrationVIResult(posterior, torch.stack(history))


class GaussianCalibration:
    """Marginalize a zero-mean GP discrepancy while inferring its hyperparameters.

    The caller supplies a physical mean, a discrepancy covariance (for example
    from a GPyTorch kernel), and a joint prior in explicit inference coordinates.
    Both model callbacks receive the complete parameter vector. Noise variance
    may be scalar or observation-specific, in squared physical output units.
    """

    def __init__(
        self,
        inputs: Tensor,
        observed: Tensor,
        physical_model: Callable[[Tensor, Tensor], Tensor],
        discrepancy_covariance: Callable[[Tensor, Tensor, Tensor], Tensor],
        noise_variance: Tensor | float,
        log_prior: Callable[[Tensor], Tensor],
    ) -> None:
        if inputs.ndim != 2 or observed.shape != inputs.shape[:1] or not observed.numel():
            raise ValueError("Expected inputs (n, d) and observations (n,).")
        noise = torch.as_tensor(noise_variance, dtype=observed.dtype, device=observed.device)
        if noise.ndim == 0:
            noise = noise.expand_as(observed)
        if noise.shape != observed.shape or not torch.isfinite(noise).all() or (noise <= 0).any():
            raise ValueError("Noise variances must be finite and strictly positive.")
        self.inputs = inputs
        self.observed = observed
        self.physical_model = physical_model
        self.discrepancy_covariance = discrepancy_covariance
        self.noise_variance = noise
        self.log_prior = log_prior

    def log_likelihood(self, theta: Tensor) -> Tensor:
        """Gaussian marginal likelihood after integrating out the discrepancy."""
        mean = self.physical_model(self.inputs, theta)
        covariance = self.discrepancy_covariance(self.inputs, self.inputs, theta)
        if covariance.shape != (self.observed.numel(), self.observed.numel()):
            raise ValueError("Discrepancy covariance must have shape (n, n).")
        covariance = covariance + torch.diag(self.noise_variance)
        return gaussian_calibration_log_likelihood(self.observed, mean, covariance)

    def __call__(self, theta: Tensor) -> Tensor:
        """Unnormalized joint log posterior, compatible with all four inference methods."""
        prior = self.log_prior(theta)
        if prior.ndim != 0:
            raise ValueError("Expected a scalar joint log prior.")
        if torch.isneginf(prior):
            return prior
        return self.log_likelihood(theta) + prior

    def conditional_prediction(
        self, inputs: Tensor, theta: Tensor, *, jitter: float = 0.0
    ) -> MultivariateNormal:
        """Latent response distribution conditional on a joint parameter draw.

        This conditions the discrepancy on the training residuals. Observation
        noise at new locations is not included. Positive jitter explicitly adds
        a diagonal numerical regularizer in squared output units. Negative
        eigenvalues beyond that budget are rejected, not silently repaired.
        """
        if inputs.ndim != 2 or inputs.shape[-1] != self.inputs.shape[-1]:
            raise ValueError("Prediction inputs must match the training feature dimension.")
        if not isfinite(jitter) or jitter < 0:
            raise ValueError("Prediction jitter must be finite and nonnegative.")
        train_mean = self.physical_model(self.inputs, theta)
        test_mean = self.physical_model(inputs, theta)
        kernel = self.discrepancy_covariance
        train_cov = kernel(self.inputs, self.inputs, theta) + torch.diag(self.noise_variance)
        cross_cov = kernel(self.inputs, inputs, theta)
        test_cov = kernel(inputs, inputs, theta)
        factor = torch.linalg.cholesky(train_cov)
        weights = torch.cholesky_solve((self.observed - train_mean).unsqueeze(-1), factor)
        mean = test_mean + (cross_cov.mT @ weights).squeeze(-1)
        covariance = test_cov - cross_cov.mT @ torch.cholesky_solve(cross_cov, factor)
        covariance = (covariance + covariance.mT) / 2
        if jitter > 0:
            covariance = repair_gaussian_covariance(covariance, atol=jitter)
            covariance = covariance + jitter * torch.eye(
                covariance.shape[-1], dtype=covariance.dtype, device=covariance.device
            )
        return MultivariateNormal(mean, covariance_matrix=covariance)


@dataclass(frozen=True)
class CalibrationIdentifiability:
    """Local data sensitivity, not a proof of global parameter identifiability."""

    singular_values: Tensor
    right_singular_vectors: Tensor
    rank: int
    condition_number: Tensor


def calibration_identifiability(
    prediction: Callable[[Tensor], Tensor],
    theta: Tensor,
    *,
    covariance: Tensor | None = None,
    relative_tolerance: float = 1e-6,
    full_matrices: bool = True,
    strict: bool = False,
) -> CalibrationIdentifiability:
    """SVD of the local mean Jacobian, optionally whitened by fixed covariance.

    Rank and conditioning depend on parameter units. This diagnostic does not
    measure information carried by parameter-dependent covariance or priors.
    Right singular vectors are rows in descending singular value order.
    Set full_matrices=False to return only min(outputs, parameters) rows
    and avoid constructing a full null-space basis for wide Jacobians.
    Set strict=True to have autograd reject predictions disconnected from
    theta, including those depending only on trainable model parameters.
    """
    if theta.ndim != 1 or not theta.numel() or not 0 < relative_tolerance < 1:
        raise ValueError("Expected a parameter vector and tolerance between zero and one.")
    if type(full_matrices) is not bool or type(strict) is not bool:
        raise TypeError("full_matrices and strict must be boolean.")
    jacobian = torch.autograd.functional.jacobian(prediction, theta, strict=strict)
    if jacobian.ndim != 2 or not jacobian.numel() or not torch.isfinite(jacobian).all():
        raise ValueError("Expected a finite vector-valued prediction Jacobian.")
    if covariance is not None:
        if covariance.shape != (jacobian.shape[0], jacobian.shape[0]):
            raise ValueError("Covariance shape must match prediction dimension.")
        factor = torch.linalg.cholesky(covariance)
        jacobian = torch.linalg.solve_triangular(factor, jacobian, upper=False)
    _, singular, directions = torch.linalg.svd(jacobian, full_matrices=full_matrices)
    rank = int((singular > relative_tolerance * singular.max()).sum().item())
    condition = (
        singular[0] / singular[-1] if rank == theta.numel() else singular.new_tensor(float("inf"))
    )
    return CalibrationIdentifiability(singular, directions, rank, condition)


@dataclass(frozen=True)
class CalibrationPredictiveMoments:
    """Moments of a posterior predictive mixture, not a Gaussian approximation."""

    mean: Tensor
    conditional_covariance: Tensor
    parameter_covariance: Tensor

    @property
    def covariance_matrix(self) -> Tensor:
        return self.conditional_covariance + self.parameter_covariance


def calibration_predictive_moments(
    predict: Callable[[Tensor], MultivariateNormal],
    samples: Tensor,
) -> CalibrationPredictiveMoments:
    """Integrate conditional predictions using equally weighted joint draws.

    Leading sample dimensions (including chains) are flattened. The covariance
    decomposition uses the law of total covariance and empirical mixture weights.
    """
    if samples.ndim < 2 or not samples.numel() or not torch.isfinite(samples).all():
        raise ValueError("Expected nonempty finite parameter draws.")
    means = []
    covariances = []
    for theta in samples.reshape(-1, samples.shape[-1]):
        distribution = predict(theta)
        if distribution.mean.ndim != 1:
            raise ValueError("Expected unbatched vector predictions.")
        means.append(distribution.mean)
        covariances.append(distribution.covariance_matrix)
    stacked = torch.stack(means)
    mean = stacked.mean(dim=0)
    centered = stacked - mean
    return CalibrationPredictiveMoments(
        mean,
        torch.stack(covariances).mean(dim=0),
        centered.mT @ centered / stacked.shape[0],
    )


def calibration_prior_sensitivity(
    log_likelihood: Callable[[Tensor], Tensor],
    log_priors: list[Callable[[Tensor], Tensor]],
    initial: Tensor,
    *,
    max_iter: int = 100,
) -> tuple[CalibrationResult, ...]:
    """Refit MAP estimates under alternative priors in the same coordinates.

    All fits use the same initial state. This is a local MAP sensitivity
    diagnostic, not a comparison of complete posterior distributions.
    """
    if not log_priors:
        raise ValueError("At least one prior is required.")
    results = []
    for prior in log_priors:

        def density(theta: Tensor, current_prior=prior) -> Tensor:
            return log_likelihood(theta) + current_prior(theta)

        results.append(fit_calibration_map(density, initial, max_iter=max_iter))
    return tuple(results)


def calibration_split_rhat(samples: Tensor) -> Tensor:
    """Classical split R-hat per parameter, for at least two chains.

    Constant chains return infinity rather than falsely indicating convergence.
    This is not rank-normalized R-hat and cannot certify convergence.
    """
    if (
        samples.ndim != 3
        or samples.shape[0] < 2
        or samples.shape[1] < 4
        or samples.shape[2] < 1
        or not samples.is_floating_point()
        or not torch.isfinite(samples).all()
    ):
        raise ValueError("Expected finite draws from at least two chains with four draws each.")
    half = samples.shape[1] // 2
    split = torch.cat((samples[:, :half], samples[:, -half:]), dim=0)
    within = split.var(dim=1, unbiased=True).mean(dim=0)
    between = half * split.mean(dim=1).var(dim=0, unbiased=True)
    pooled = (half - 1) / half * within + between / half
    return torch.where(within > 0, (pooled / within).sqrt(), torch.full_like(within, torch.inf))


def calibration_posterior_sensitivity(
    log_likelihood: Callable[[Tensor], Tensor],
    log_priors: list[Callable[[Tensor], Tensor]],
    infer: Callable[[Callable[[Tensor], Tensor]], Tensor],
) -> tuple[Tensor, ...]:
    """Refit posterior draws under each prior using a caller-specified inference method.

    The inference callback controls initialization and sampling settings. Returned
    draws retain their original chain dimensions and use the same coordinates.
    """
    if not log_priors:
        raise ValueError("At least one prior is required.")
    results = []
    for prior in log_priors:

        def density(theta: Tensor, current_prior=prior) -> Tensor:
            return log_likelihood(theta) + current_prior(theta)

        draws = infer(density)
        if draws.ndim < 2 or not draws.numel() or not torch.isfinite(draws).all():
            raise ValueError("Inference must return nonempty finite parameter draws.")
        results.append(draws)
    return tuple(results)


def sample_calibration_prediction(
    predict: Callable[[Tensor], MultivariateNormal],
    samples: Tensor,
    *,
    num_samples: int = 1000,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample an equally weighted predictive mixture without Gaussian moment matching.

    A single joint parameter draw is used for all prediction locations in each
    sample, preserving spatial correlation. The generator must match the device.
    """
    if samples.ndim < 2 or not samples.numel() or not torch.isfinite(samples).all():
        raise ValueError("Expected nonempty finite parameter draws.")
    if num_samples < 1:
        raise ValueError("Expected a positive sample count.")
    flat = samples.reshape(-1, samples.shape[-1])
    indices = torch.randint(flat.shape[0], (num_samples,), device=flat.device, generator=generator)
    draws = []
    for index in indices:
        distribution = predict(flat[index])
        mean = distribution.mean
        if mean.ndim != 1:
            raise ValueError("Expected unbatched vector predictions.")
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        draws.append(mean + distribution.scale_tril @ noise)
    return torch.stack(draws)
