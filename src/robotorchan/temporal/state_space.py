"""Exact continuous-time state-space representations of half-integer Matérn GPs."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LinearStateSpace:
    """Stationary zero-mean continuous-time linear Gaussian state model.

    F is the drift, P_inf the stationary state covariance, H the observation
    matrix. Observation noise is supplied separately to the filter.
    """

    F: Tensor
    P_inf: Tensor
    H: Tensor

    def discretize(self, dt: Tensor) -> tuple[Tensor, Tensor]:
        """Exact transition and process covariance for a nonnegative interval."""
        if dt.ndim != 0 or not torch.isfinite(dt) or dt < 0:
            raise ValueError("dt must be a finite nonnegative scalar")
        A = torch.matrix_exp(self.F * dt)
        Q = self.P_inf - A @ self.P_inf @ A.T
        return A, (Q + Q.T) * 0.5


def matern_state_space(
    lengthscale: Tensor, variance: Tensor, *, nu: float = 1.5
) -> LinearStateSpace:
    """Return exact stationary Matérn state matrices for nu=0.5, 1.5, 2.5.

    Scalars must share dtype/device and be strictly positive. Tensor algebra
    preserves gradients with respect to the two covariance parameters.
    State coordinates are f and its time derivatives, in physical time units.
    """
    if nu not in (0.5, 1.5, 2.5):
        raise ValueError("exact finite state representation requires nu=0.5, 1.5 or 2.5")
    for value in (lengthscale, variance):
        if (
            value.ndim != 0
            or not value.is_floating_point()
            or not torch.isfinite(value)
            or value <= 0
        ):
            raise ValueError("lengthscale and variance must be finite positive floating scalars")
    if lengthscale.dtype != variance.dtype or lengthscale.device != variance.device:
        raise ValueError("lengthscale and variance must share dtype and device")
    lam = math.sqrt(2 * nu) / lengthscale
    zero = torch.zeros_like(lam)
    one = torch.ones_like(lam)
    if nu == 0.5:
        F = -lam.reshape(1, 1)
        P = variance.reshape(1, 1)
    elif nu == 1.5:
        F = torch.stack((zero, one, -lam.square(), -2 * lam)).reshape(2, 2)
        P = variance * torch.diag(torch.stack((one, lam.square())))
    else:
        l2 = lam.square()
        F = torch.stack((zero, one, zero, zero, zero, one, -(lam**3), -3 * l2, -3 * lam)).reshape(
            3, 3
        )
        P = variance * torch.stack(
            (one, zero, -l2 / 3, zero, l2 / 3, zero, -l2 / 3, zero, l2.square())
        ).reshape(3, 3)
    H = torch.eye(F.shape[0], dtype=F.dtype, device=F.device)[:1]
    return LinearStateSpace(F, P, H)
