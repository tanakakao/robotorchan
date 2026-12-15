"""Gaussian parameter information gain for linearized experimental design."""

import torch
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
