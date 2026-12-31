"""Simulation design at fixed inverse observations."""

import torch
from torch import Tensor

from robotorchan.acquisition.active_learning.functional import qFunctionalVariance
from robotorchan.inverse.posterior import InversePosterior
from robotorchan.inverse.problem import _check_tensor
from robotorchan.inverse.surrogate import BoTorchForward


@torch.no_grad()
def make_inverse_variance_reduction(
    target: InversePosterior,
    reference_points: Tensor,
    *,
    simulator_variance: float,
    quadrature_weights: Tensor | None = None,
) -> qFunctionalVariance:
    """Reduce scalar emulator variance under a frozen physical posterior.

    Reference rows [r,d] are physical parameters. Use nonnegative integration
    weights [r] for physical volume (equal by default), including any proposal
    correction. The mass is proportional to volume times prior times likelihood.
    simulator_variance is the positive variance of a new simulator evaluation
    in output units. Rebuild after updating the GP. Scores are per new point.

    With target_fidelities, reference_points contain only physical parameters.
    The returned acquisition takes full designs at their actual fidelities
    and scores reduction at the fixed target. Charge candidate costs separately.
    """
    problem = target.problem
    forward = problem.forward
    if not isinstance(forward, BoTorchForward):
        raise TypeError("Simulation design requires a BoTorchForward.")
    if (
        forward.input_map is not None
        or forward.coordinate_grid is not None
        or problem.observation_operator is not None
        or forward.model.num_outputs != 1
    ):
        raise ValueError("Expected a scalar GP queried directly in physical coordinates.")
    _check_tensor("reference_points", reference_points, problem.observed)
    if reference_points.ndim != 2:
        raise ValueError("Expected reference_points [r,d].")
    problem._validate_theta(reference_points)
    if not target.prior.support.check(reference_points).all():
        raise ValueError("Reference points must lie in prior support.")
    log_prior = target.prior.log_prob(reference_points)
    _check_tensor("log prior", log_prior, reference_points)
    if log_prior.shape != (len(reference_points),):
        raise ValueError("Expected one log prior per reference point.")
    if quadrature_weights is not None:
        _check_tensor("quadrature_weights", quadrature_weights, reference_points)
        if (
            quadrature_weights.shape != log_prior.shape
            or not torch.isfinite(quadrature_weights).all()
            or (quadrature_weights < 0).any()
        ):
            raise ValueError("Expected finite nonnegative quadrature_weights [r].")
        log_prior = log_prior + quadrature_weights.log()
    log_mass = log_prior + target.log_likelihood(reference_points)
    if not torch.isfinite(log_mass.max()):
        raise ValueError("Expected finite positive total posterior mass.")
    return qFunctionalVariance(
        forward.model,
        reference_points=forward._target_inputs(reference_points).detach().clone(),
        reference_weights=log_mass.softmax(0),
        noise_variance=simulator_variance,
    )
