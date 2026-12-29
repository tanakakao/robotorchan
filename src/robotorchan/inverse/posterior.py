"""Direct posterior targets for continuous inverse problems."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import Distribution, MultivariateNormal, Transform

from robotorchan.inverse.problem import InverseProblem, _check_tensor
from robotorchan.physics.calibration import gaussian_calibration_log_likelihood


def _check_event(name: str, distribution: Distribution, size: int) -> None:
    if not isinstance(distribution, Distribution):
        raise TypeError(f"{name} must be a torch distribution.")
    if distribution.batch_shape or distribution.event_shape != (size,):
        raise ValueError(f"{name} must have empty batch shape and event shape ({size},).")
    if distribution.support.is_discrete:
        raise ValueError(f"{name} must be continuous.")


@dataclass(frozen=True, eq=False, kw_only=True)
class InversePosterior:
    """Unnormalized scalar log posterior for a deterministic forward model.

    prior is a joint distribution in physical coordinates. noise is either
    a full covariance [n, n] for centered Gaussian errors before masking, or
    a joint additive error distribution over the m retained entries, ordered
    as in InverseEvaluation. Use Independent for products of scalar densities.

    An optional bijection maps a raw vector to a physical vector of equal
    dimension. Calling the target includes its log absolute Jacobian once.
    log_likelihood always takes physical coordinates and supports batches.
    """

    problem: InverseProblem
    prior: Distribution
    noise: Tensor | Distribution
    transform: Transform | None = None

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
        if isinstance(self.noise, Tensor):
            _check_tensor("covariance", self.noise, y)
            if self.noise.shape != (n, n) or not torch.isfinite(self.noise).all():
                raise ValueError("Expected a finite covariance over the full observation event.")
            if not torch.allclose(self.noise, self.noise.mT):
                raise ValueError("Covariance must be symmetric.")
            if torch.linalg.cholesky_ex(self.noise).info.item():
                raise ValueError("Covariance must be positive definite.")
        else:
            mask = self.problem.mask
            _check_event("noise", self.noise, n if mask is None else int(mask.sum().item()))

    def log_likelihood(self, theta: Tensor) -> Tensor:
        """Normalized log density of retained observations at physical theta [..., d]."""
        result = self.problem.evaluate(theta)
        if isinstance(self.noise, Tensor):
            covariance = self.noise
            if self.problem.mask is not None:
                i = result.indices
                covariance = covariance.index_select(0, i).index_select(1, i)
            if theta.ndim == 1:
                value = gaussian_calibration_log_likelihood(
                    result.observed, result.predicted, covariance
                )
            else:
                value = MultivariateNormal(result.predicted, covariance).log_prob(result.observed)
        else:
            residual = result.residual
            valid = self.noise.support.check(residual)
            if valid.all():
                value = self.noise.log_prob(residual)
            else:
                value = theta.new_full(theta.shape[:-1], -torch.inf)
                if valid.any():
                    scores = self.noise.log_prob(residual[valid])
                    _check_tensor("log likelihood", scores, theta)
                    value[valid] = scores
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
