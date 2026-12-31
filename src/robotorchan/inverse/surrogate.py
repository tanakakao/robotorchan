"""Latent BoTorch predictions for inverse problems."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real

import torch
from botorch.acquisition.utils import project_to_target_fidelity
from botorch.models.model import Model
from botorch.posteriors import Posterior
from torch import Tensor

from robotorchan.functional.outputs import coordinate_posterior
from robotorchan.functional.uncertainty import check_curve_covariance_size, curve_covariance
from robotorchan.inverse.problem import (
    InverseEvaluation,
    InverseProblem,
    LinearObservation,
    _check_tensor,
)
from robotorchan.models.base import normalize_feature_dims


@dataclass(frozen=True, eq=False)
class BoTorchForward:
    """Adapt a native BoTorch model to a callable posterior-mean simulator.

    By default each parameter vector is one query and the event shape is [m].
    An explicit input_map converts [..., d] to [..., q, p] joint model inputs
    and gives event shape [q, m]. Leading axes are independent evaluation
    batches, never pooled into the joint query axis. For scalar coordinate
    GPs, supply coordinate_grid [k] to query k outputs per design jointly.

    target_fidelities fixes model columns outside the inferred parameters.
    Supply theta (or input_map output) without those columns. Indices refer
    to the augmented design before appending any curve coordinate.
    """

    model: Model
    input_map: Callable[[Tensor], Tensor] | None = None
    coordinate_grid: Tensor | None = None
    target_fidelities: dict[int, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, Model):
            raise TypeError("Expected a BoTorch Model.")
        if self.model.batch_shape:
            raise ValueError("Model batches cannot stand in for parameter batches.")
        if self.input_map is not None and not callable(self.input_map):
            raise TypeError("input_map must be callable.")

        if self.coordinate_grid is not None:
            if not isinstance(self.coordinate_grid, Tensor):
                raise TypeError("coordinate_grid must be a tensor.")
            if not hasattr(self.model, "raw_train_X"):
                raise TypeError("Expected a coordinate GP with raw_train_X.")

        targets = self.target_fidelities
        if targets is not None:
            if (
                not isinstance(targets, dict)
                or not targets
                or any(
                    isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                    for v in targets.values()
                )
            ):
                raise ValueError("Provide a nonempty target_fidelities map with finite values.")
            object.__setattr__(self, "target_fidelities", dict(targets))

    def _target_inputs(self, x: Tensor) -> Tensor:
        targets = self.target_fidelities
        if targets is None:
            return x
        width = x.size(-1) + len(targets)
        train = getattr(self.model, "raw_train_X", None)
        if train is not None and train.size(-1) != width + int(self.coordinate_grid is not None):
            raise ValueError("Supply all non-fidelity design columns only.")
        dims = normalize_feature_dims(tuple(targets), width, name="target_fidelities")
        projected = project_to_target_fidelity(
            x, d=width, target_fidelities=dict(zip(dims, targets.values(), strict=True))
        )
        if not torch.isfinite(projected).all():
            raise ValueError("Target fidelities must be finite in the design dtype.")
        return projected

    def posterior(self, theta: Tensor, *, max_covariance_bytes: int | None = None) -> Posterior:
        """Return the native latent posterior with mean [..., q, m]."""
        if (
            not theta.is_floating_point()
            or theta.ndim == 0
            or not theta.numel()
            or not torch.isfinite(theta).all()
        ):
            raise ValueError("Expected finite floating parameters [..., d].")
        x = theta.unsqueeze(-2) if self.input_map is None else self.input_map(theta)
        _check_tensor("model inputs", x, theta)
        if (
            x.ndim != theta.ndim + 1
            or x.shape[:-2] != theta.shape[:-1]
            or not x.numel()
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected finite model inputs with shape [..., q, p].")
        x = self._target_inputs(x)
        if self.coordinate_grid is None:
            posterior = self.model.posterior(x, observation_noise=False)
        else:
            posterior = coordinate_posterior(
                self.model, x, self.coordinate_grid, max_covariance_bytes=max_covariance_bytes
            )
        mean = posterior.mean
        _check_tensor("latent mean", mean, theta)
        if (
            mean.ndim != x.ndim
            or mean.shape[:-1] != x.shape[:-1]
            or not mean.numel()
            or not torch.isfinite(mean).all()
        ):
            raise ValueError("Expected a finite latent mean with shape [..., q, m].")
        if self.coordinate_grid is None and max_covariance_bytes is not None:
            check_curve_covariance_size(mean.shape, mean.dtype, max_covariance_bytes)
        return posterior

    def _event_mean(self, posterior: Posterior) -> Tensor:
        return posterior.mean.squeeze(-2) if self.input_map is None else posterior.mean

    def __call__(self, theta: Tensor) -> Tensor:
        """Evaluate the plug-in mean without requesting a dense covariance."""
        return self._event_mean(self.posterior(theta))


def evaluate_surrogate(
    problem: InverseProblem,
    theta: Tensor,
    *,
    max_covariance_bytes: int | None = None,
) -> tuple[InverseEvaluation, Tensor]:
    """Return the plug-in evaluation and aligned latent covariance from one query.

    Both covariance axes follow the retained flattened event order. The byte
    limit applies before masking to the latent and projected matrices.
    A LinearObservation on a single output vector propagates both moments.
    Measurement noise is excluded.
    """
    forward = problem.forward
    if not isinstance(forward, BoTorchForward):
        raise TypeError("Joint moments require a BoTorchForward simulator.")
    operator = problem.observation_operator
    if operator is not None and (
        type(operator) is not LinearObservation or forward.input_map is not None
    ):
        raise ValueError(
            "Joint moments require a linear observation operator on one output vector."
        )
    problem._validate_theta(theta)
    posterior = forward.posterior(theta, max_covariance_bytes=max_covariance_bytes)
    result = problem._evaluate_prediction(theta, forward._event_mean(posterior))
    covariance = curve_covariance(posterior, max_covariance_bytes=max_covariance_bytes)
    _check_tensor("latent covariance", covariance, theta)
    n = problem.observed.numel()
    if operator is not None:
        check_curve_covariance_size((*theta.shape[:-1], 1, n), theta.dtype, max_covariance_bytes)
        h = operator.matrix
        covariance = h @ covariance @ h.mT
    if covariance.shape != (*theta.shape[:-1], n, n) or not torch.isfinite(covariance).all():
        raise ValueError("Expected a finite joint covariance over the full event.")
    if problem.mask is not None:
        covariance = covariance.index_select(-2, result.indices).index_select(-1, result.indices)
    return result, covariance
