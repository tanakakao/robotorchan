"""Local identifiability in the observed coordinates of an inverse problem."""

import torch
from torch import Tensor

from robotorchan.inverse.posterior import _check_covariance, _retained
from robotorchan.inverse.problem import InverseProblem, _check_tensor
from robotorchan.physics.calibration import CalibrationIdentifiability, calibration_identifiability


def inverse_identifiability(
    problem: InverseProblem,
    theta: Tensor,
    *,
    covariance: Tensor | None = None,
    relative_tolerance: float = 1e-6,
) -> CalibrationIdentifiability:
    """Diagnose the differentiable mean at one physical parameter vector [d].

    Supply fixed positive definite covariance over the full flattened
    observation event before masking, or omit for the unweighted Jacobian.
    Both axes follow the same mask as the observed prediction.

    With m retained observations, right_singular_vectors has [min(m, d), d]
    shape. Its first rank rows span the locally informed parameter directions
    in the supplied units. The remaining rows need not span the null space.
    This ignores priors, covariance derivatives and global ambiguities.
    Autograd raises RuntimeError for a disconnected response.
    """
    if not isinstance(problem, InverseProblem):
        raise TypeError("problem must be an InverseProblem.")
    _check_tensor("theta", theta, problem.observed)
    if theta.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected float32 or float64 parameters.")
    if covariance is not None:
        _check_covariance(covariance, problem.observed)
        covariance = _retained(covariance, problem._observation_indices())

    return calibration_identifiability(
        lambda point: problem.evaluate(point).predicted,
        theta,
        covariance=covariance,
        relative_tolerance=relative_tolerance,
        full_matrices=False,
        strict=True,
    )
