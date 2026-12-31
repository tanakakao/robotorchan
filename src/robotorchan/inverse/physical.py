"""Bridge constrained physical parameters to the Gaussian calibration API."""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from robotorchan.inverse.posterior import _check_discrepancy_covariance
from robotorchan.inverse.problem import _check_tensor
from robotorchan.physics.calibration import GaussianCalibration
from robotorchan.physics.parameters import PhysicalParameter
from robotorchan.physics.simulator import SimulatorAdapter


def make_physical_calibration(
    inputs: Tensor,
    observed: Tensor,
    *,
    parameters: Sequence[PhysicalParameter],
    physical_model: Callable[[Tensor, Tensor], Tensor] | SimulatorAdapter,
    discrepancy_covariance: Callable[[Tensor, Tensor, Tensor], Tensor],
    noise_variance: Tensor | float,
) -> GaussianCalibration:
    """Build a GaussianCalibration whose inference coordinates are raw scalars.

    Each parameter needs an independent scalar prior in physical units.
    Callbacks receive physical values in parameter order without modifying
    the modules. A SimulatorAdapter receives one concatenated [x, values]
    row at a time and supports evaluation only. Discrepancy is independent
    of measurement noise and excludes it. Use the returned target directly
    for raw-space inference, including its change of variables exactly once.
    """
    if not isinstance(observed, Tensor) or not observed.is_floating_point():
        raise TypeError("Expected floating observations.")
    if observed.ndim != 1 or not observed.numel() or not torch.isfinite(observed).all():
        raise ValueError("Expected finite observations [n].")

    def check_inputs(x: Tensor) -> None:
        _check_tensor("inputs", x, observed)
        if x.ndim != 2 or not x.numel() or not torch.isfinite(x).all():
            raise ValueError("Expected finite inputs [n, d].")

    check_inputs(inputs)
    if isinstance(noise_variance, Tensor):
        _check_tensor("noise_variance", noise_variance, observed)
    if not callable(physical_model) and not isinstance(physical_model, SimulatorAdapter):
        raise TypeError("Expected a physical model or SimulatorAdapter.")
    if not callable(discrepancy_covariance):
        raise TypeError("Expected a discrepancy covariance callback.")
    params = tuple(parameters)
    if not params or not all(isinstance(p, PhysicalParameter) for p in params):
        raise ValueError("Expected a nonempty sequence of PhysicalParameter instances.")
    for p in params:
        _check_tensor("parameter", p.raw_value, observed)
        prior = getattr(p, "physical_prior", None)
        if prior is None or prior.batch_shape or prior.event_shape or prior.support.is_discrete:
            raise ValueError("Each parameter needs a continuous scalar physical prior.")

    def values(raw: Tensor) -> Tensor:
        _check_tensor("raw parameters", raw, observed)
        if raw.shape != (len(params),) or not torch.isfinite(raw).all():
            raise ValueError("Expected one finite raw coordinate per parameter.")
        result = torch.stack([p.value_from_raw(r) for p, r in zip(params, raw, strict=True)])
        if not torch.isfinite(result).all():
            raise ValueError("Expected finite physical values.")
        for p, v in zip(params, result, strict=True):
            bounds = getattr(p, "raw_value_constraint", None)
            if bounds is not None and not (bounds.lower_bound < v < bounds.upper_bound):
                raise ValueError("Transform saturated at an open physical bound.")
        return result

    def log_prior(raw: Tensor) -> Tensor:
        theta = values(raw)
        terms = []
        for p, v, r in zip(params, theta, raw, strict=True):
            if not p.physical_prior.support.check(v):
                return raw.new_tensor(-torch.inf)
            term = p.raw_log_prior(r)
            _check_tensor("raw log prior", term, observed)
            if term.ndim or torch.isnan(term) or torch.isposinf(term):
                raise ValueError("Expected a valid scalar raw log prior.")
            terms.append(term)
        return torch.stack(terms).sum()

    def mean(x: Tensor, raw: Tensor) -> Tensor:
        check_inputs(x)
        theta = values(raw)
        if isinstance(physical_model, SimulatorAdapter):
            rows = torch.cat((x, theta.expand(len(x), -1)), dim=-1)
            return physical_model.evaluate(rows).squeeze(-1)
        result = physical_model(x, theta)
        _check_tensor("physical mean", result, observed)
        if result.shape != (len(x),) or not torch.isfinite(result).all():
            raise ValueError("Expected a finite physical mean [n].")
        return result

    def covariance(x: Tensor, z: Tensor, raw: Tensor) -> Tensor:
        check_inputs(x)
        check_inputs(z)
        result = discrepancy_covariance(x, z, values(raw))
        if x is z:
            _check_discrepancy_covariance(result, x, len(x))
            return (result + result.mT) * 0.5
        _check_tensor("cross covariance", result, observed)
        if result.shape != (len(x), len(z)) or not torch.isfinite(result).all():
            raise ValueError("Expected a finite discrepancy cross covariance [n, m].")
        return result

    return GaussianCalibration(inputs, observed, mean, covariance, noise_variance, log_prior)
