"""Conditional coefficient calibration for a selected symbolic equation."""

from collections.abc import Callable

import torch
from torch import Tensor

from robotorchan.physics.calibration import GaussianCalibration
from robotorchan.physics.equation_discovery import EquationLibrary, SparseEquationResult


def equation_calibration(
    library: EquationLibrary,
    result: SparseEquationResult,
    inputs: Tensor,
    observed: Tensor,
    *,
    discrepancy_covariance: Callable[[Tensor, Tensor, Tensor], Tensor],
    noise_variance: Tensor | float,
    log_prior: Callable[[Tensor], Tensor],
    output: int = 0,
) -> tuple[GaussianCalibration, Tensor]:
    """Return existing calibration problem and initial active coefficients.

    The inference vector contains selected coefficients in physical units
    and library order. The supplied covariance and prior receive that vector.
    Structure selection is treated as fixed; this is not model averaging.
    Use separate calibration observations to avoid reusing discovery data
    as an informative prior and likelihood. Empty support is not calibratable.
    """
    if library.variables != result.variables or library.expressions != result.expressions:
        raise ValueError("Library must match the fitted equation.")
    if type(output) is not int or not 0 <= output < result.coefficients.shape[1]:
        raise ValueError("Output index is outside fitted equations.")
    active = result.support[:, output].to(device=inputs.device)
    if not active.any():
        raise ValueError("Cannot calibrate an equation with empty support.")
    initial = result.coefficients[:, output].to(inputs)[active].detach().clone()

    def mean(x: Tensor, theta: Tensor) -> Tensor:
        if theta.shape != initial.shape:
            raise ValueError("Coefficient vector must match selected support.")
        return library(x)[..., active] @ theta

    problem = GaussianCalibration(
        inputs, observed, mean, discrepancy_covariance, noise_variance, log_prior
    )
    return problem, initial
