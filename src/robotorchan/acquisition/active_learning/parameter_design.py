"""Gaussian parameter information gain for linearized experimental design."""

from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.utils.transforms import concatenate_pending_points
from torch import Tensor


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
    return factor.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)


class qGaussianParameterInformationGain(AcquisitionFunction):
    """Joint parameter information gain with differentiable experiment sensitivities.

    Unlike posterior variance of the response, the design target is the
    parameter vector. No predictive GP model is required. The caller provides
    sensitivities and conditional observation covariances in consistent units.
    Pending points are treated as additional observations in the joint design.
    Reconstruct the acquisition after updating the parameter posterior.
    """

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

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        """Evaluate joint information for inputs of shape (..., q, d)."""
        sensitivity = self.sensitivity_function(X)
        covariance = self.observation_covariance_function(X)
        p = self.parameter_covariance.shape[-1]
        q = X.shape[-2]
        if sensitivity.shape != (*X.shape[:-1], p):
            raise ValueError("Sensitivity function must return (..., q, p).")
        if covariance.shape[-2:] != (q, q):
            raise ValueError("Observation covariance function must return (..., q, q).")
        return gaussian_parameter_information_gain(
            sensitivity, self.parameter_covariance.to(X), covariance
        )
