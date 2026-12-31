"""Posterior targets for continuous inverse problems."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent, MultivariateNormal, Normal, Transform

from robotorchan.inverse.dynamic import StateSpaceNoise
from robotorchan.inverse.problem import InverseProblem, _check_tensor
from robotorchan.inverse.surrogate import evaluate_surrogate
from robotorchan.physics.calibration import gaussian_calibration_log_likelihood
from robotorchan.uq.quadrature import quadrature_rule


def _check_event(name: str, distribution: Distribution, size: int) -> None:
    if not isinstance(distribution, Distribution):
        raise TypeError(f"{name} must be a torch distribution.")
    if distribution.batch_shape or distribution.event_shape != (size,):
        raise ValueError(f"{name} must have empty batch shape and event shape ({size},).")
    if distribution.support.is_discrete:
        raise ValueError(f"{name} must be continuous.")


def _draw_prior(
    problem: InverseProblem, prior: Distribution, count: int
) -> tuple[Tensor, Tensor | None]:
    """Draw physical parameters and identify rows inside optional bounds."""
    points = prior.sample((count,))
    _check_tensor("prior samples", points, problem.observed)
    if points.shape != (count, problem.parameter_dim) or not torch.isfinite(points).all():
        raise ValueError("Expected finite physical prior samples [particles, parameters].")
    if problem.bounds is None:
        return points, None
    lower, upper = problem.bounds
    return points, ((points >= lower) & (points <= upper)).all(-1)


def _retained(matrix: Tensor, indices: Tensor) -> Tensor:
    if matrix.size(-1) == indices.numel():
        return matrix
    return matrix.index_select(-2, indices).index_select(-1, indices)


def _check_covariance(covariance: Tensor, observed: Tensor) -> None:
    n = observed.numel()
    _check_tensor("covariance", covariance, observed)
    if covariance.shape != (n, n) or not torch.isfinite(covariance).all():
        raise ValueError("Expected a finite covariance over the full observation event.")
    if not torch.allclose(covariance, covariance.mT):
        raise ValueError("Covariance must be symmetric.")
    if torch.linalg.cholesky_ex(covariance).info.item():
        raise ValueError("Covariance must be positive definite.")


def _check_discrepancy_covariance(d: Tensor, reference: Tensor, n: int) -> None:
    _check_tensor("discrepancy covariance", d, reference)
    if d.shape != (n, n) or not torch.isfinite(d).all():
        raise ValueError("Expected finite discrepancy covariance over the full event.")
    tol = torch.finfo(d.dtype).eps * n * d.abs().max()
    if (d - d.mT).abs().max() > tol or torch.linalg.eigvalsh(d).min() < -tol:
        raise ValueError("Discrepancy covariance must be symmetric positive semidefinite.")


def _error_density(noise: Distribution, residual: Tensor) -> Tensor:
    valid = noise.support.check(residual)
    if valid.all():
        return noise.log_prob(residual)
    value = residual.new_full(residual.shape[:-1], -torch.inf)
    if valid.any():
        scores = noise.log_prob(residual[valid])
        _check_tensor("log likelihood", scores, residual)
        value[valid] = scores
    return value


def _integrate_error(
    noise: Distribution, residual: Tensor, covariance: Tensor, order: int
) -> Tensor:
    # Transform fixed standard nodes here so gradients also flow through the factor.
    standard = Independent(Normal(residual.new_zeros(residual.size(-1)), 1.0), 1)
    rule = quadrature_rule(standard, order)
    offsets = rule.inputs @ torch.linalg.cholesky(covariance).mT
    scores = _error_density(noise, residual.unsqueeze(-2) - offsets)
    _check_tensor("quadrature scores", scores, residual)
    if scores.shape != (*residual.shape[:-1], rule.weights.numel()):
        raise ValueError("Expected one log likelihood per quadrature node.")
    return torch.logsumexp(scores + rule.weights.log(), dim=-1)


@dataclass(frozen=True, eq=False, kw_only=True)
class InversePosterior:
    """Unnormalized scalar log posterior for direct and surrogate forward models.

    prior is a joint distribution in physical coordinates. noise can be
    a full covariance [n, n] for centered Gaussian errors before masking, or
    a joint additive error distribution over the m retained entries, ordered
    as in InverseEvaluation. Use Independent for products of scalar densities.

    For a joint trajectory, StateSpaceNoise instead models the residual
    with a linear Gaussian state and independent-in-time measurement errors.

    Set marginalize_surrogate to integrate a BoTorchForward latent Gaussian.
    discrepancy_covariance is an independent centered Gaussian term [n, n].
    These errors and measurement noise must be conditionally independent.
    For non-Gaussian noise, integrating either term requires an explicit
    Gauss-Hermite quadrature_order and positive definite added covariance.

    An optional bijection maps a raw vector to a physical vector of equal
    dimension. Calling the target includes its log absolute Jacobian once.
    log_likelihood always takes physical coordinates and supports batches.
    """

    problem: InverseProblem
    prior: Distribution
    noise: Tensor | Distribution | StateSpaceNoise
    transform: Transform | None = None
    marginalize_surrogate: bool = False
    discrepancy_covariance: Tensor | None = None
    max_covariance_bytes: int | None = None
    quadrature_order: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.problem, InverseProblem):
            raise TypeError("problem must be an InverseProblem.")
        _check_event("prior", self.prior, self.problem.parameter_dim)
        if self.transform is not None and (
            not isinstance(self.transform, Transform) or not self.transform.bijective
        ):
            raise ValueError("transform must be a bijective torch Transform.")
        y = self.problem.observed
        n = y.numel()
        if isinstance(self.noise, StateSpaceNoise):
            self.noise._check_event(y)
            if self.marginalize_surrogate or self.discrepancy_covariance is not None:
                raise ValueError("StateSpaceNoise cannot integrate extra dense covariances.")
        elif isinstance(self.noise, Tensor):
            _check_covariance(self.noise, y)
        else:
            mask = self.problem.mask
            _check_event("noise", self.noise, n if mask is None else int(mask.sum().item()))

        if type(self.marginalize_surrogate) is not bool:
            raise TypeError("marginalize_surrogate must be boolean.")
        if self.max_covariance_bytes is not None and not self.marginalize_surrogate:
            raise ValueError("max_covariance_bytes requires surrogate marginalization.")
        d = self.discrepancy_covariance
        if d is not None:
            _check_discrepancy_covariance(d, y, n)
        gaussian = (
            isinstance(self.noise, Tensor)
            or type(self.noise) is MultivariateNormal
            or (type(self.noise) is Independent and type(self.noise.base_dist) is Normal)
        )
        if (self.marginalize_surrogate or d is not None) and not gaussian:
            if type(self.quadrature_order) is not int or not 2 <= self.quadrature_order <= 128:
                raise ValueError("Non-Gaussian integration requires quadrature_order in [2, 128].")
        elif self.quadrature_order is not None:
            raise ValueError("quadrature_order is only for non-Gaussian integration.")

    def log_likelihood(self, theta: Tensor) -> Tensor:
        """Normalized log density of retained observations at physical theta [..., d]."""
        if isinstance(self.noise, StateSpaceNoise):
            return self.noise.log_likelihood(self.problem, theta)
        extra = None
        if self.marginalize_surrogate:
            result, extra = evaluate_surrogate(
                self.problem, theta, max_covariance_bytes=self.max_covariance_bytes
            )
        else:
            result = self.problem.evaluate(theta)
        if self.discrepancy_covariance is not None:
            d = _retained(self.discrepancy_covariance, result.indices)
            d = (d + d.mT) * 0.5
            extra = d if extra is None else extra + d

        noise = self.noise
        if isinstance(noise, Distribution) and extra is None:
            value = _error_density(noise, result.residual)
        elif isinstance(noise, Distribution) and self.quadrature_order is not None:
            value = _integrate_error(noise, result.residual, extra, self.quadrature_order)
        else:
            predicted = result.predicted
            if isinstance(noise, Tensor):
                covariance = _retained(noise, result.indices)
            else:
                _check_tensor("noise mean", noise.mean, theta)
                predicted = predicted + noise.mean
                covariance = (
                    noise.covariance_matrix
                    if isinstance(noise, MultivariateNormal)
                    else torch.diag(noise.variance)
                )
                _check_tensor("noise covariance", covariance, theta)
            if extra is not None:
                covariance = covariance + extra
            if theta.ndim == 1:
                value = gaussian_calibration_log_likelihood(result.observed, predicted, covariance)
            else:
                value = MultivariateNormal(predicted, covariance).log_prob(result.observed)
        _check_tensor("log likelihood", value, theta)
        if (
            value.shape != theta.shape[:-1]
            or torch.isnan(value).any()
            or torch.isposinf(value).any()
        ):
            raise ValueError("Expected one valid log likelihood per candidate.")
        return value

    def __call__(self, coordinates: Tensor) -> Tensor:
        """Log target for one vector. Exclude unsupported parameters before simulation."""
        problem = self.problem
        _check_tensor("coordinates", coordinates, problem.observed)
        if coordinates.shape != (problem.parameter_dim,) or not torch.isfinite(coordinates).all():
            raise ValueError("Expected one finite parameter vector.")
        if self.transform is not None and not self.transform.domain.check(coordinates).all():
            raise ValueError("Coordinates outside transform domain.")
        theta = coordinates if self.transform is None else self.transform(coordinates)
        _check_tensor("physical parameters", theta, coordinates)
        if theta.shape != coordinates.shape or not torch.isfinite(theta).all():
            raise ValueError("Transform must preserve vector shape and return finite parameters.")
        if problem.bounds is not None:
            lower, upper = problem.bounds
            if ((theta < lower) | (theta > upper)).any():
                return theta.new_tensor(-torch.inf)
        if not self.prior.support.check(theta).all():
            return theta.new_tensor(-torch.inf)
        prior = self.prior.log_prob(theta)
        _check_tensor("log prior", prior, coordinates)
        if prior.ndim or torch.isnan(prior) or torch.isposinf(prior):
            raise ValueError("Expected a scalar log prior without NaN or positive infinity.")
        if torch.isneginf(prior):
            return prior
        if self.transform is not None:
            jacobian = self.transform.log_abs_det_jacobian(coordinates, theta)
            _check_tensor("log Jacobian", jacobian, coordinates)
            if jacobian.shape not in ((), theta.shape) or not torch.isfinite(jacobian).all():
                raise ValueError("Expected a finite scalar or elementwise log Jacobian.")
            prior = prior + jacobian.sum()
            if not torch.isfinite(prior):
                raise ValueError("Transformed log prior is not finite.")
        return prior + self.log_likelihood(theta)
