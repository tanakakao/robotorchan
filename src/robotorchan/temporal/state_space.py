"""Exact continuous-time state-space representations of half-integer Matérn GPs."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


def _van_loan_blocks(drift: Tensor, diffusion: Tensor, dt: Tensor) -> tuple[Tensor, Tensor]:
    """Return the transition and upper-right block of the Van Loan exponential.

    Callers own input validation, scaling, and covariance assembly. This
    primitive has no stationarity assumption and preserves autograd.
    """
    zeros = torch.zeros_like(drift)
    top = torch.cat((drift, diffusion), dim=-1)
    bottom = torch.cat((zeros, -drift.T), dim=-1)
    block = torch.cat((top, bottom), dim=-2)
    d = drift.shape[0]
    exponential = torch.matrix_exp(block * dt)
    return exponential[:d, :d], exponential[:d, d:]


@dataclass(frozen=True)
class LinearStateSpace:
    """Stationary zero-mean continuous-time linear Gaussian state model.

    F is the drift, P_inf the stationary state covariance, H the observation
    matrix. Observation noise is supplied separately to the filter.
    """

    F: Tensor
    P_inf: Tensor
    H: Tensor
    diffusion: Tensor | None = None

    def discretize(self, dt: Tensor) -> tuple[Tensor, Tensor]:
        """Exact transition and process covariance for a nonnegative interval."""
        if dt.ndim != 0 or not torch.isfinite(dt) or dt < 0:
            raise ValueError("dt must be a finite nonnegative scalar")
        if dt.dtype != self.F.dtype or dt.device != self.F.device:
            raise ValueError("dt must match system dtype/device")
        A = torch.matrix_exp(self.F * dt)
        # For small intervals the stationary subtraction can lose precision.
        # Van Loan's block exponential avoids cancellation in this regime.
        if self.diffusion is not None and torch.linalg.matrix_norm(self.F * dt) < 0.5:
            _, cross = _van_loan_blocks(self.F, self.diffusion, dt)
            Q = cross @ A.T
        else:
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
    # Continuous white-noise intensity in the final derivative coordinate.
    intensity = variance * lam * 2
    if nu == 1.5:
        intensity = 4 * variance * lam**3
    elif nu == 2.5:
        intensity = 16 * variance * lam**5 / 3
    last = torch.eye(F.shape[0], dtype=F.dtype, device=F.device)[-1]
    diffusion = intensity * torch.outer(last, last)
    return LinearStateSpace(F, P, H, diffusion)


def _validate_covariance(value: Tensor) -> None:
    if not torch.allclose(value, value.T):
        raise ValueError("Covariance must be symmetric.")
    scale = value.abs().amax().clamp_min(torch.finfo(value.dtype).tiny)
    if (torch.linalg.eigvalsh(value) < -100 * torch.finfo(value.dtype).eps * scale).any():
        raise ValueError("Covariance must be positive semidefinite.")
