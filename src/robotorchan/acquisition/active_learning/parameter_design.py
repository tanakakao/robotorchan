"""Gaussian parameter information gain for linearized experimental design."""

from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.utils.transforms import concatenate_pending_points
from torch import Tensor
from torch.distributions import MultivariateNormal

from robotorchan.physics.calibration import GaussianCalibration


def _parameter_update_factors(
    sensitivity: Tensor,
    parameter_covariance: Tensor,
    observation_covariance: Tensor,
) -> tuple[Tensor, Tensor]:
    """Factor prior covariance and whitened posterior precision."""
    if sensitivity.ndim < 2 or not sensitivity.is_floating_point():
        raise ValueError("Sensitivity must be a floating-point (..., q, p) tensor.")
    q, p = sensitivity.shape[-2:]
    if (
        min(q, p) < 1
        or parameter_covariance.shape != (p, p)
        or observation_covariance.shape[-2:] != (q, q)
    ):
        raise ValueError("Covariance dimensions must match sensitivity.")
    for value in (sensitivity, parameter_covariance, observation_covariance):
        if (
            value.dtype != sensitivity.dtype
            or value.device != sensitivity.device
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Inputs must share finite floating-point dtype and device.")
    for covariance in (parameter_covariance, observation_covariance):
        if not torch.allclose(covariance, covariance.mT):
            raise ValueError("Covariances must be symmetric.")
    parameter_factor = torch.linalg.cholesky(parameter_covariance)
    observation_factor = torch.linalg.cholesky(observation_covariance)
    whitened = torch.linalg.solve_triangular(
        observation_factor, sensitivity @ parameter_factor, upper=False
    )
    identity = torch.eye(p, dtype=sensitivity.dtype, device=sensitivity.device)
    factor = torch.linalg.cholesky(identity + whitened.mT @ whitened)
    return parameter_factor, factor


def gaussian_parameter_information_gain(
    sensitivity: Tensor,
    parameter_covariance: Tensor,
    observation_covariance: Tensor,
) -> Tensor:
    """Return joint information in nats for each proposed observation batch.

    Sensitivity has shape (..., q, p), parameter covariance (p, p), and
    observation covariance (..., q, q), broadcastable over design batches.
    The latter is conditional on the parameters and includes observation
    noise and any fixed discrepancy covariance. Both covariances must be
    positive definite. The result is exact for a linear Gaussian model and
    a local approximation when sensitivity is a nonlinear mean Jacobian.
    Parameter-dependent observation covariance is not modeled by this rule.
    """
    _, factor = _parameter_update_factors(
        sensitivity, parameter_covariance, observation_covariance
    )
    return factor.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)


def gaussian_parameter_posterior_covariance(
    sensitivity: Tensor,
    parameter_covariance: Tensor,
    observation_covariance: Tensor,
) -> Tensor:
    """Return covariance after a joint linear Gaussian observation batch.

    Arguments have the same contract as gaussian_parameter_information_gain.
    No observations are needed because this covariance is outcome-independent.
    Use Cholesky solves rather than explicitly inverting the precision matrix.
    """
    prior_factor, precision_factor = _parameter_update_factors(
        sensitivity, parameter_covariance, observation_covariance
    )
    root = torch.linalg.solve_triangular(precision_factor, prior_factor.mT, upper=False)
    return root.mT @ root


class _GaussianParameterDesign(AcquisitionFunction):
    """Shared validated inputs for Gaussian parameter design criteria."""

    def __init__(
        self,
        parameter_covariance: Tensor,
        sensitivity_function: Callable[[Tensor], Tensor],
        observation_covariance_function: Callable[[Tensor], Tensor],
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(model=None)
        if (
            parameter_covariance.ndim != 2
            or parameter_covariance.shape[0] != parameter_covariance.shape[1]
            or not parameter_covariance.shape[0]
            or not parameter_covariance.is_floating_point()
            or not torch.isfinite(parameter_covariance).all()
            or not torch.allclose(parameter_covariance, parameter_covariance.mT)
        ):
            raise ValueError("Expected a finite symmetric parameter covariance.")
        torch.linalg.cholesky(parameter_covariance)
        self.register_buffer("parameter_covariance", parameter_covariance.detach().clone())
        self.sensitivity_function = sensitivity_function
        self.observation_covariance_function = observation_covariance_function
        self.set_X_pending(X_pending)

    def _design_moments(self, X: Tensor) -> tuple[Tensor, Tensor]:
        sensitivity = self.sensitivity_function(X)
        covariance = self.observation_covariance_function(X)
        p = self.parameter_covariance.shape[-1]
        q = X.shape[-2]
        if sensitivity.shape != (*X.shape[:-1], p):
            raise ValueError("Sensitivity function must return (..., q, p).")
        if covariance.shape[-2:] != (q, q):
            raise ValueError("Observation covariance function must return (..., q, q).")
        return sensitivity, covariance


class qGaussianParameterInformationGain(_GaussianParameterDesign):
    """Joint parameter information gain with differentiable experiment sensitivities.

    No predictive GP model is required. Pending points are additional joint
    observations. Reconstruct after updating the parameter posterior.
    """

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        """Evaluate joint information for inputs of shape (..., q, d)."""
        sensitivity, covariance = self._design_moments(X)
        return gaussian_parameter_information_gain(
            sensitivity, self.parameter_covariance.to(X), covariance
        )


class qGaussianOptimalDesign(_GaussianParameterDesign):
    """Reduce posterior uncertainty for a linear Gaussian experimental design.

    A: parameter trace; E: largest parameter covariance eigenvalue;
    c: variance of one linear functional (one reference sensitivity row);
    G: maximum latent prediction variance on a finite reference set;
    I: weighted mean latent prediction variance on a finite reference set.
    Scores are prior loss minus posterior loss, in the criterion's own units.
    Use qGaussianParameterInformationGain for D-optimal design (nats).
    """

    def __init__(
        self,
        parameter_covariance: Tensor,
        sensitivity_function: Callable[[Tensor], Tensor],
        observation_covariance_function: Callable[[Tensor], Tensor],
        *,
        criterion: str = "a",
        target_sensitivities: Tensor | None = None,
        target_weights: Tensor | None = None,
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(
            parameter_covariance, sensitivity_function, observation_covariance_function, X_pending
        )
        criterion = criterion.lower()
        if criterion not in ("a", "e", "c", "g", "i"):
            raise ValueError("Expected criterion a, e, c, g or i; use parameter EIG for d.")
        self.criterion = criterion
        if criterion in ("a", "e"):
            if target_sensitivities is not None:
                raise ValueError("A and E criteria do not accept target sensitivities.")
        elif (
            target_sensitivities is None
            or target_sensitivities.ndim != 2
            or target_sensitivities.shape[0] < 1
            or target_sensitivities.shape[1] != parameter_covariance.shape[0]
            or not target_sensitivities.is_floating_point()
            or not torch.isfinite(target_sensitivities).all()
        ):
            raise ValueError("Expected finite target sensitivities (n_targets, p).")
        if criterion == "c" and target_sensitivities.shape[0] != 1:
            raise ValueError("c-optimality requires exactly one target sensitivity row.")
        if target_weights is not None:
            if criterion != "i":
                raise ValueError("Target weights are supported only for I-optimality.")
            if (
                target_weights.shape != (target_sensitivities.shape[0],)
                or not target_weights.is_floating_point()
                or not torch.isfinite(target_weights).all()
                or (target_weights < 0).any()
                or not (target_weights > 0).any()
            ):
                raise ValueError("Expected finite nonnegative target weights with positive mass.")
            target_weights = target_weights / target_weights.max()
            target_weights = target_weights / target_weights.sum()
        self.register_buffer(
            "target_sensitivities",
            None if target_sensitivities is None else target_sensitivities.detach().clone(),
        )
        self.register_buffer(
            "target_weights", None if target_weights is None else target_weights.detach().clone()
        )

    def _loss(self, covariance: Tensor) -> Tensor:
        if self.criterion == "a":
            return covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        if self.criterion == "e":
            return torch.linalg.eigvalsh(covariance)[..., -1]
        targets = self.target_sensitivities.to(covariance)
        variances = ((targets @ covariance) * targets).sum(dim=-1)
        if self.criterion == "c":
            return variances.squeeze(-1)
        if self.criterion == "g":
            return variances.amax(dim=-1)
        if self.target_weights is None:
            return variances.mean(dim=-1)
        return (variances * self.target_weights.to(covariance)).sum(dim=-1)

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        """Evaluate joint reduction, including pending locations, in loss units."""
        sensitivity, covariance = self._design_moments(X)
        prior = self.parameter_covariance.to(X)
        posterior = gaussian_parameter_posterior_covariance(sensitivity, prior, covariance)
        return self._loss(prior) - self._loss(posterior)


def make_calibration_information_gain(
    calibration: GaussianCalibration,
    parameter_posterior: MultivariateNormal,
    observation_variance: float,
    *,
    jitter: float = 1e-8,
    X_pending: Tensor | None = None,
) -> qGaussianParameterInformationGain:
    """Local parameter EIG using the conditioned discrepancy mean and covariance.

    Linearize the conditional predictive mean at the posterior mean and freeze
    the conditional covariance there. Independent new measurement noise is
    added to the conditioned latent discrepancy covariance. This approximation
    excludes information in parameter-dependent covariance. The posterior must
    be unbatched and expressed in the calibration inference coordinates.
    Pending locations are included in the joint design by the underlying acquisition.
    """
    if parameter_posterior.batch_shape:
        raise ValueError("Expected an unbatched parameter posterior.")
    if not 0 < observation_variance < float("inf") or not 0 < jitter < float("inf"):
        raise ValueError("Expected positive finite observation variance and jitter.")
    theta = parameter_posterior.mean.detach()

    def sensitivity(X: Tensor) -> Tensor:
        q, d = X.shape[-2:]
        values = [
            torch.autograd.functional.jacobian(
                lambda t, points=points: (
                    calibration.conditional_prediction(points, t, jitter=jitter).mean
                ),
                theta.to(points),
                create_graph=torch.is_grad_enabled(),
            )
            for points in X.reshape(-1, q, d)
        ]
        return torch.stack(values).reshape(*X.shape[:-1], theta.numel())

    def covariance(X: Tensor) -> Tensor:
        q, d = X.shape[-2:]
        values = [
            calibration.conditional_prediction(
                points, theta.to(points), jitter=jitter
            ).covariance_matrix
            for points in X.reshape(-1, q, d)
        ]
        noise = observation_variance * torch.eye(q, dtype=X.dtype, device=X.device)
        return torch.stack(values).reshape(*X.shape[:-2], q, q) + noise

    return qGaussianParameterInformationGain(
        parameter_posterior.covariance_matrix, sensitivity, covariance, X_pending=X_pending
    )
