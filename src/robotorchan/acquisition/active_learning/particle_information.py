"""Information about discrete posterior hypotheses with Gaussian observations."""

import math
from collections.abc import Callable, Sequence

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.utils.transforms import concatenate_pending_points
from torch import Tensor
from torch.distributions import MultivariateNormal

from robotorchan.physics.calibration import GaussianCalibration


def _scalar_gaussian_log_density(means: Tensor, factor: Tensor, draws: Tensor) -> Tensor:
    """Evaluate univariate densities without batched triangular solves."""
    scale = factor[..., 0, 0][..., None, None, :]
    location = means[..., 0][..., None, None, :]
    residual = (draws.squeeze(-1).unsqueeze(-1) - location) / scale
    return -0.5 * (residual.square() + math.log(2 * math.pi)) - scale.log()


def gaussian_mixture_information_gain(
    means: Tensor,
    covariances: Tensor,
    base_samples: Tensor,
    *,
    weights: Tensor | None = None,
    groups: Tensor | None = None,
) -> Tensor:
    """Estimate mutual information between a hypothesis and joint observations.

    Means have shape (..., h, q), covariances (..., h, q, q), and standard
    normal base samples (s, q). All h hypotheses are enumerated, with s
    reparameterized observations per hypothesis. The same base samples
    are used for every hypothesis and candidate to stabilize optimization.
    Optional weights (h,) describe posterior hypothesis probabilities.
    Integer groups (h,) identify model structures shared by multiple particles.
    When supplied, estimate information about the group, marginalizing its
    internal parameter uncertainty rather than identifying individual particles.
    The result is a Monte Carlo approximation in nats, not a Gaussian
    approximation to the predictive mixture or a guaranteed lower bound.
    """
    if means.ndim < 2 or not means.is_floating_point():
        raise ValueError("Expected floating-point means (..., h, q).")
    h, q = means.shape[-2:]
    if (
        min(h, q) < 1
        or covariances.shape != (*means.shape, q)
        or base_samples.ndim != 2
        or base_samples.shape[-1] != q
        or not base_samples.shape[0]
    ):
        raise ValueError("Invalid hypothesis, covariance or base sample dimensions.")
    for value in (means, covariances, base_samples):
        if (
            value.dtype != means.dtype
            or value.device != means.device
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Inputs must share finite floating-point dtype and device.")
    if not torch.allclose(covariances, covariances.mT):
        raise ValueError("Observation covariances must be symmetric.")
    if weights is None:
        log_weights = means.new_full((h,), -math.log(h))
    else:
        if (
            weights.shape != (h,)
            or weights.dtype != means.dtype
            or weights.device != means.device
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("Expected finite nonnegative hypothesis weights (h,).")
        positive = weights > 0
        safe_weights = torch.where(positive, weights, 1.0)
        log_weights = safe_weights.log().masked_fill(~positive, -torch.inf)
        log_weights = torch.log_softmax(log_weights, dim=0)
    if groups is not None and (
        groups.shape != (h,)
        or groups.dtype != torch.long
        or groups.device != means.device
        or (groups < 0).any()
    ):
        raise ValueError("Expected nonnegative integer hypothesis groups (h,).")
    # Exclude zero-probability components before evaluating their densities.
    active = log_weights.isfinite()
    means = means[..., active, :]
    covariances = covariances[..., active, :, :]
    log_weights = log_weights[active]
    factor = torch.linalg.cholesky(covariances)
    draws = means.unsqueeze(-2) + base_samples @ factor.mT
    # (..., generating hypothesis, draw, evaluated hypothesis)
    if q == 1:
        log_density = _scalar_gaussian_log_density(means, factor, draws)
    else:
        distribution = MultivariateNormal(
            means.unsqueeze(-3).unsqueeze(-3),
            scale_tril=factor.unsqueeze(-4).unsqueeze(-4),
        )
        log_density = distribution.log_prob(draws.unsqueeze(-2))
    log_mixture = torch.logsumexp(log_density + log_weights, dim=-1)
    if groups is None:
        log_conditional = -0.5 * (
            q * math.log(2 * math.pi) + base_samples.square().sum(dim=-1)
        ) - factor.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1).unsqueeze(-1)
    else:
        active_groups = groups[active]
        same_group = active_groups[:, None] == active_groups[None, :]
        group_weights = log_weights.expand_as(same_group).masked_fill(~same_group, -torch.inf)
        conditional_weights = group_weights - torch.logsumexp(group_weights, dim=-1, keepdim=True)
        log_conditional = torch.logsumexp(log_density + conditional_weights.unsqueeze(-2), dim=-1)
    return ((log_conditional - log_mixture).mean(dim=-1) * log_weights.exp()).sum(dim=-1)


class qParticleInformationGain(AcquisitionFunction):
    """Joint EIG for a finite posterior over parameters or model hypotheses.

    The prediction callback returns means (..., h, q) and observation
    covariances (..., h, q, q). Base samples (s, max_q) are fixed, including
    during optimization. Pending locations consume part of max_q.
    Optional group labels change the learning target from particles to model
    structures or equation supports without changing the observation model.
    """

    def __init__(
        self,
        prediction: Callable[[Tensor], tuple[Tensor, Tensor]],
        base_samples: Tensor,
        *,
        weights: Tensor | None = None,
        X_pending: Tensor | None = None,
        groups: Tensor | None = None,
    ) -> None:
        super().__init__(model=None)
        if (
            base_samples.ndim != 2
            or not base_samples.numel()
            or not base_samples.is_floating_point()
            or not torch.isfinite(base_samples).all()
        ):
            raise ValueError("Expected finite base samples (s, max_q).")
        self.prediction = prediction
        self.register_buffer("base_samples", base_samples.detach().clone())
        self.register_buffer("weights", None if weights is None else weights.detach().clone())
        self.register_buffer("groups", None if groups is None else groups.detach().clone())
        self.set_X_pending(X_pending)

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        q = X.shape[-2]
        if not 1 <= q <= self.base_samples.shape[-1]:
            raise ValueError("Joint candidate count exceeds base sample dimension.")
        means, covariances = self.prediction(X)
        if means.shape[:-2] != X.shape[:-2] or means.shape[-1] != q:
            raise ValueError("Prediction must return means (..., h, q).")
        return gaussian_mixture_information_gain(
            means,
            covariances,
            self.base_samples[:, :q].to(X),
            weights=None if self.weights is None else self.weights.to(X),
            groups=None if self.groups is None else self.groups.to(device=X.device),
        )


def _calibration_particle_prediction(
    calibration: GaussianCalibration,
    parameter_samples: Tensor,
    observation_variance: float,
    jitter: float,
) -> Callable[[Tensor], tuple[Tensor, Tensor]]:
    """Prepare conditional observation moments without constructing an acquisition."""
    if (
        parameter_samples.ndim < 2
        or not parameter_samples.numel()
        or not parameter_samples.is_floating_point()
        or not torch.isfinite(parameter_samples).all()
    ):
        raise ValueError("Expected finite joint parameter samples (..., p).")
    if not 0 < observation_variance < float("inf") or not 0 < jitter < float("inf"):
        raise ValueError("Expected positive finite observation variance and jitter.")
    draws = parameter_samples.detach().reshape(-1, parameter_samples.shape[-1]).clone()

    def prediction(X: Tensor) -> tuple[Tensor, Tensor]:
        q, d = X.shape[-2:]
        means = []
        covariances = []
        noise = observation_variance * torch.eye(q, dtype=X.dtype, device=X.device)
        for points in X.reshape(-1, q, d):
            predictions = [
                calibration.conditional_prediction(points, theta, jitter=jitter)
                for theta in draws.to(points)
            ]
            means.append(torch.stack([posterior.mean for posterior in predictions]))
            covariances.append(
                torch.stack([posterior.covariance_matrix + noise for posterior in predictions])
            )
        h = draws.shape[0]
        return (
            torch.stack(means).reshape(*X.shape[:-2], h, q),
            torch.stack(covariances).reshape(*X.shape[:-2], h, q, q),
        )

    return prediction


def make_particle_calibration_information_gain(
    calibration: GaussianCalibration,
    parameter_samples: Tensor,
    observation_variance: float,
    base_samples: Tensor,
    *,
    weights: Tensor | None = None,
    jitter: float = 1e-8,
    X_pending: Tensor | None = None,
) -> qParticleInformationGain:
    """Build EIG over joint calibration draws, including nonlinear responses.

    Flatten leading sample dimensions (including chains). Each draw is one
    finite hypothesis in the same inference coordinates as calibration.
    The conditional latent discrepancy is conditioned on existing data;
    independent new measurement noise is added separately. Pending rows
    consume part of the supplied base-sample dimension.
    """
    prediction = _calibration_particle_prediction(
        calibration, parameter_samples, observation_variance, jitter
    )
    return qParticleInformationGain(prediction, base_samples, weights=weights, X_pending=X_pending)


def update_gaussian_hypothesis_log_weights(
    log_weights: Tensor,
    observed: Tensor,
    means: Tensor,
    covariances: Tensor,
) -> Tensor:
    """Update finite hypothesis probabilities using a joint Gaussian likelihood.

    Inputs have shapes (h,), (q,), (h, q), and (h, q, q), respectively.
    The supplied predictive likelihood must be conditional on all previous
    observations. Correlated measurements in one batch are evaluated jointly.
    Return normalized log weights, preserving zero-probability hypotheses.
    This is a finite Bayes update, not particle rejuvenation or resampling.
    """
    if means.ndim != 2 or not means.is_floating_point():
        raise ValueError("Expected floating-point hypothesis means (h, q).")
    h, q = means.shape
    if (
        min(h, q) < 1
        or log_weights.shape != (h,)
        or observed.shape != (q,)
        or covariances.shape != (h, q, q)
    ):
        raise ValueError("Invalid hypothesis or observation dimensions.")
    for value in (log_weights, observed, covariances):
        if value.dtype != means.dtype or value.device != means.device:
            raise ValueError("Inputs must share dtype and device.")
    if (
        torch.isnan(log_weights).any()
        or torch.isposinf(log_weights).any()
        or not torch.isfinite(log_weights).any()
    ):
        raise ValueError("Expected valid log weights with positive total mass.")
    if any(not torch.isfinite(value).all() for value in (observed, means, covariances)):
        raise ValueError("Observations and predictive moments must be finite.")
    if not torch.allclose(covariances, covariances.mT):
        raise ValueError("Observation covariances must be symmetric.")
    active = log_weights.isfinite()
    likelihood = MultivariateNormal(
        means[active], scale_tril=torch.linalg.cholesky(covariances[active])
    ).log_prob(observed)
    updated = torch.full_like(log_weights, -torch.inf)
    # Remove arbitrary common offsets before adding evidence. Otherwise a
    # large finite log prior can round away differences in the likelihood.
    prior = log_weights[active] - log_weights[active].amax()
    if not torch.isfinite(likelihood).any():
        raise ValueError("Observation has no finite predictive likelihood.")
    likelihood = likelihood - likelihood.amax()
    updated[active] = prior + likelihood
    if not torch.isfinite(updated).any():
        raise ValueError("Observation has no finite predictive likelihood.")
    return torch.log_softmax(updated, dim=0)


def make_model_discrimination_information_gain(
    calibrations: Sequence[GaussianCalibration],
    parameter_samples: Sequence[Tensor],
    model_probabilities: Tensor,
    observation_variance: float,
    base_samples: Tensor,
    *,
    jitter: float = 1e-8,
    X_pending: Tensor | None = None,
) -> qParticleInformationGain:
    """Discriminate calibrated models, marginalizing within-model draws.

    Each calibration must describe the same observed experiment history and
    candidate observation, but may have a different parameter dimension.
    Model probabilities must already account for the observed data; this
    function does not estimate evidence or infer model prior probabilities.
    Draws within each model are equally weighted, regardless of draw count.
    Pending rows consume part of the supplied base-sample dimension.
    """
    count = len(calibrations)
    if count < 2 or len(parameter_samples) != count:
        raise ValueError("Expected at least two aligned calibration hypotheses.")
    if (
        model_probabilities.shape != (count,)
        or not model_probabilities.is_floating_point()
        or not torch.isfinite(model_probabilities).all()
        or (model_probabilities < 0).any()
        or not (model_probabilities > 0).any()
    ):
        raise ValueError("Expected finite nonnegative model probabilities.")
    components = [
        _calibration_particle_prediction(calibration, samples, observation_variance, jitter)
        for calibration, samples in zip(calibrations, parameter_samples, strict=True)
    ]
    sizes = [samples.numel() // samples.shape[-1] for samples in parameter_samples]
    weights = torch.cat(
        [
            probability.expand(size) / size
            for probability, size in zip(model_probabilities, sizes, strict=True)
        ]
    )
    groups = torch.repeat_interleave(
        torch.arange(count, device=model_probabilities.device),
        torch.tensor(sizes, device=model_probabilities.device),
    )

    def prediction(X: Tensor) -> tuple[Tensor, Tensor]:
        moments = [component(X) for component in components]
        return (
            torch.cat([mean for mean, _ in moments], dim=-2),
            torch.cat([covariance for _, covariance in moments], dim=-3),
        )

    return qParticleInformationGain(
        prediction, base_samples, weights=weights, groups=groups, X_pending=X_pending
    )
