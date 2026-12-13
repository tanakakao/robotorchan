"""Continuous linear physical dynamics without a stationary-prior assumption."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PhysicalLinearDynamics:
    """Linear SDE with drift F, diffusion intensity D and observation map H.

    dx = F x dt + L dW, where D = L L.T. No stability or stationary
    covariance is assumed. Initial moments are explicitly supplied at the
    first time. This is a prediction primitive, not a filtering engine.
    """

    F: Tensor
    diffusion: Tensor
    H: Tensor

    def __post_init__(self) -> None:
        d = self.F.shape[0] if self.F.ndim == 2 else 0
        if (
            not d
            or self.F.shape != (d, d)
            or self.diffusion.shape != (d, d)
            or self.H.ndim != 2
            or self.H.shape[1] != d
            or not self.H.shape[0]
            or not self.F.is_floating_point()
            or any(
                value.dtype != self.F.dtype
                or value.device != self.F.device
                or not torch.isfinite(value).all()
                for value in (self.F, self.diffusion, self.H)
            )
        ):
            raise ValueError("Expected finite aligned physical state matrices.")
        _validate_covariance(self.diffusion)

    def discretize(self, dt: Tensor) -> tuple[Tensor, Tensor]:
        """Exact transition and integrated diffusion by Van Loan exponentiation."""
        if (
            dt.ndim != 0
            or dt.dtype != self.F.dtype
            or dt.device != self.F.device
            or not torch.isfinite(dt)
            or dt < 0
        ):
            raise ValueError("Expected aligned finite nonnegative duration.")
        d = self.F.shape[0]
        # Scaling and composition avoid exponentiating a large unstable
        # inverse-drift block for long intervals of stable dynamics.
        scale = torch.linalg.matrix_norm(self.F * dt).detach().item()
        if not torch.isfinite(self.F * dt).all() or scale > 1e6:
            raise ValueError("Physical drift-duration product is too large.")
        halvings = 0
        while scale > 0.5:
            scale /= 2
            halvings += 1
        zeros = torch.zeros_like(self.F)
        block = torch.cat(
            (
                torch.cat((self.F, self.diffusion), dim=-1),
                torch.cat((zeros, -self.F.T), dim=-1),
            ),
            dim=-2,
        )
        exponential = torch.matrix_exp(block * (dt / 2**halvings))
        A = exponential[:d, :d]
        Q = exponential[:d, d:] @ A.T
        for _ in range(halvings):
            Q = Q + A @ Q @ A.T
            A = A @ A
        if not torch.isfinite(A).all() or not torch.isfinite(Q).all():
            raise ValueError("Nonfinite physical transition moments.")
        return A, (Q + Q.T) * 0.5

    def joint_moments(
        self, times: Tensor, initial_mean: Tensor, initial_covariance: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return output mean (n,m) and point-major joint covariance (n*m,n*m).

        The initial distribution is defined at times[0], included in the
        result. No observation noise or future conditioning is performed.
        """
        d = self.F.shape[0]
        if (
            times.ndim != 1
            or not len(times)
            or not (times.diff() > 0).all()
            or initial_mean.shape != (d,)
            or initial_covariance.shape != (d, d)
            or any(
                value.dtype != self.F.dtype
                or value.device != self.F.device
                or not torch.isfinite(value).all()
                for value in (times, initial_mean, initial_covariance)
            )
        ):
            raise ValueError("Expected increasing times and aligned initial moments.")
        _validate_covariance(initial_covariance)
        mean, cov = initial_mean, initial_covariance
        means = [self.H @ mean]
        blocks = [[self.H @ cov @ self.H.T]]
        crosses = [cov]
        for dt in times.diff():
            A, Q = self.discretize(dt)
            mean = A @ mean
            cov = A @ cov @ A.T + Q
            cov = (cov + cov.T) * 0.5
            crosses = [A @ cross for cross in crosses]
            row = [self.H @ cross @ self.H.T for cross in crosses]
            for previous, cross in zip(blocks, row, strict=True):
                previous.append(cross.T)
            blocks.append([*row, self.H @ cov @ self.H.T])
            crosses.append(cov)
            means.append(self.H @ mean)
        return torch.stack(means), torch.cat([torch.cat(row, dim=-1) for row in blocks])


def _validate_covariance(value: Tensor) -> None:
    if not torch.allclose(value, value.T):
        raise ValueError("Covariance must be symmetric.")
    scale = value.abs().amax().clamp_min(torch.finfo(value.dtype).tiny)
    if (torch.linalg.eigvalsh(value) < -100 * torch.finfo(value.dtype).eps * scale).any():
        raise ValueError("Covariance must be positive semidefinite.")
