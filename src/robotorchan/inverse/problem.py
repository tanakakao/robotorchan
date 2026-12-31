"""Tensor contracts for continuous inverse problems with shared observations."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.optim.backend_support.runtime import validate_bounds


@dataclass(frozen=True, eq=False)
class InverseEvaluation:
    """Successful evaluation at theta [..., d] in observed coordinates.

    observed is [m] and predicted is [..., m] in flattened observation order.
    indices selects the same m entries on each axis of a full event covariance.
    """

    theta: Tensor
    observed: Tensor
    predicted: Tensor
    indices: Tensor

    @property
    def residual(self) -> Tensor:
        """Observed minus predicted, with shape [..., m]."""
        return self.observed - self.predicted


def _check_tensor(name: str, value: Tensor, reference: Tensor) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor.")
    if value.dtype != reference.dtype or value.device != reference.device:
        raise ValueError(f"{name} must match observed dtype and device.")


@dataclass(frozen=True, eq=False)
class LinearObservation:
    """Apply a fixed [measurements, nodes] matrix to the last output axis."""

    matrix: Tensor

    def __post_init__(self) -> None:
        h = self.matrix
        if not isinstance(h, Tensor) or not h.is_floating_point():
            raise TypeError("Expected a floating observation matrix.")
        if h.ndim != 2 or not h.numel() or not torch.isfinite(h).all():
            raise ValueError("Expected a finite nonempty [measurements, nodes] matrix.")

    def __call__(self, prediction: Tensor) -> Tensor:
        _check_tensor("observation matrix", self.matrix, prediction)
        if prediction.ndim == 0 or prediction.size(-1) != self.matrix.size(-1):
            raise ValueError("Observation matrix width must match the final prediction axis.")
        return prediction @ self.matrix.mT


@dataclass(frozen=True, eq=False, kw_only=True)
class InverseProblem:
    """Evaluate a continuous simulator against one fixed observation event.

    theta has shape [*batch, parameter_dim]. forward receives the whole tensor
    once. An optional observation_operator maps its output to measurement space.
    Both callbacks must preserve the batch prefix, floating dtype and device.
    The final output must have shape [*batch, *observed.shape].

    bounds is an optional finite inclusive [2, parameter_dim] box. A boolean
    mask marks observed entries. Only missing data may contain NaNs. All
    simulator outputs must be finite, even at masked locations. Callback
    exceptions propagate to the caller. Treat supplied tensors as immutable.
    """

    parameter_dim: int
    observed: Tensor
    forward: Callable[[Tensor], Tensor]
    bounds: Tensor | None = None
    mask: Tensor | None = None
    observation_operator: Callable[[Tensor], Tensor] | None = None

    def __post_init__(self) -> None:
        if type(self.parameter_dim) is not int or self.parameter_dim < 1:
            raise ValueError("parameter_dim must be a positive integer.")
        if not callable(self.forward) or (
            self.observation_operator is not None and not callable(self.observation_operator)
        ):
            raise TypeError("forward and any observation_operator must be callable.")
        y = self.observed
        if not isinstance(y, Tensor) or not y.is_floating_point():
            raise TypeError("observed must be a floating-point tensor.")
        if y.ndim == 0 or not y.numel():
            raise ValueError("observed must have a nonempty event shape.")
        if self.bounds is not None:
            _check_tensor("bounds", self.bounds, y)
            validate_bounds(self.bounds)
            if self.bounds.size(1) != self.parameter_dim:
                raise ValueError("bounds width must match parameter_dim.")
        if self.mask is not None:
            mask = self.mask
            if not isinstance(mask, Tensor) or mask.dtype != torch.bool:
                raise TypeError("mask must be a boolean tensor.")
            if mask.shape != y.shape or mask.device != y.device or not mask.any():
                raise ValueError("mask must match observed shape and device and select data.")
            if torch.isinf(y).any():
                raise ValueError("Missing entries cannot be infinite.")
            y = y[mask]
        if not torch.isfinite(y).all():
            raise ValueError("Observed entries must be finite.")

    def evaluate(self, theta: Tensor) -> InverseEvaluation:
        """Validate all candidates before simulation. Fail the whole batch on error."""
        self._validate_theta(theta)
        return self._evaluate_prediction(theta, self.forward(theta))

    def _validate_theta(self, theta: Tensor) -> None:
        _check_tensor("theta", theta, self.observed)
        if not theta.numel() or theta.ndim == 0 or theta.size(-1) != self.parameter_dim:
            raise ValueError("theta must have nonempty shape [..., parameter_dim].")
        if not torch.isfinite(theta).all():
            raise ValueError("theta must be finite.")
        if self.bounds is not None:
            lower, upper = self.bounds
            if ((theta < lower) | (theta > upper)).any():
                raise ValueError("theta is outside bounds.")

    def _evaluate_prediction(self, theta: Tensor, prediction: Tensor) -> InverseEvaluation:
        y = self.observed
        batch = theta.shape[:-1]
        _check_tensor("forward output", prediction, y)
        if prediction.shape[: len(batch)] != batch or not prediction.numel():
            raise ValueError("forward must preserve batch shape and return nonempty output.")
        if not torch.isfinite(prediction).all():
            raise ValueError("forward output must be finite.")
        if self.observation_operator is not None:
            prediction = self.observation_operator(prediction)
            _check_tensor("observation_operator output", prediction, y)
            if not torch.isfinite(prediction).all():
                raise ValueError("observation_operator output must be finite.")
        if prediction.shape != batch + y.shape:
            raise ValueError("Prediction shape must equal batch shape plus observed event shape.")

        indices = self._observation_indices()
        return InverseEvaluation(
            theta,
            y.flatten().index_select(0, indices),
            prediction.flatten(start_dim=len(batch)).index_select(-1, indices),
            indices,
        )

    def _observation_indices(self) -> Tensor:
        if self.mask is None:
            return torch.arange(self.observed.numel(), device=self.observed.device)
        return self.mask.flatten().nonzero().flatten()
