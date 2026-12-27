"""Finite curve bases on a physical grid and weighted coefficient estimation."""

import math
from dataclasses import dataclass

import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior
from torch import Tensor

from robotorchan.physics.integral import trapezoid_weights
from robotorchan.reduction.output import LinearOutputPosterior, OutputPCAReducer


def _weights(grid: Tensor) -> Tensor:
    if grid.ndim != 1 or grid.dtype not in (torch.float32, torch.float64):
        raise ValueError("Use a one-dimensional float32 or float64 grid.")
    return trapezoid_weights(grid)


def _compatible(x: Tensor, grid: Tensor, width: int) -> None:
    if x.shape[-1:] != (width,) or x.device != grid.device or x.dtype != grid.dtype:
        raise ValueError("Incompatible final dimension, dtype or device.")


@dataclass(frozen=True, eq=False)
class FunctionalBasis:
    """Sampled columns [m,r] with a fixed offset. Curves use the last axis.

    Use fit_fpca on training curves only. Analytic bases need no training.
    A fitted basis can be reused on the same grid without updating its state.
    """

    grid: Tensor
    matrix: Tensor
    mean: Tensor | None = None

    def __post_init__(self) -> None:
        _weights(self.grid)
        if self.matrix.ndim != 2 or not self.matrix.numel():
            raise ValueError("Expected a nonempty basis matrix [m,r].")
        _compatible(self.matrix.T, self.grid, self.grid.numel())
        if self.mean is None:
            object.__setattr__(self, "mean", torch.zeros_like(self.grid))
        _compatible(self.mean, self.grid, self.grid.numel())
        if (
            self.mean.ndim != 1
            or not torch.isfinite(self.matrix).all()
            or not torch.isfinite(self.mean).all()
        ):
            raise ValueError("Expected finite basis columns and a finite mean vector.")

    @classmethod
    def bspline(cls, grid: Tensor, breaks: Tensor, degree: int = 3) -> "FunctionalBasis":
        """Clamped B-splines on strictly increasing breakpoints, including both ends."""
        _weights(grid)
        _weights(breaks)
        _compatible(breaks, grid, breaks.numel())
        if type(degree) is not int or degree < 1:
            raise ValueError("degree must be a positive integer.")
        if grid[0] < breaks[0] or grid[-1] > breaks[-1]:
            raise ValueError("Grid outside spline support.")
        knots = torch.cat((breaks[:1].expand(degree), breaks, breaks[-1:].expand(degree)))
        x = grid[:, None]
        cols = ((x >= knots[:-1]) & (x < knots[1:])).to(grid)
        # The last nonempty interval is closed on its right.
        cols[:, -degree - 1] += (grid == breaks[-1]).to(grid)
        for k in range(1, degree + 1):
            span = knots[k:] - knots[:-k]
            safe = torch.where(span > 0, span, torch.ones_like(span))
            alpha = (x - knots[:-k]) / safe
            cols = alpha[:, :-1] * cols[:, :-1] + (1 - alpha[:, 1:]) * cols[:, 1:]
        return cls(grid, cols)

    @classmethod
    def piecewise_linear(cls, grid: Tensor, breaks: Tensor) -> "FunctionalBasis":
        """Hat functions with coefficients equal to values at the breakpoints."""
        return cls.bspline(grid, breaks, degree=1)

    @classmethod
    def fourier(cls, grid: Tensor, harmonics: int) -> "FunctionalBasis":
        """Constant followed by sine and cosine pairs over one grid period."""
        _weights(grid)
        if type(harmonics) is not int or harmonics < 1:
            raise ValueError("harmonics must be a positive integer.")
        phase = 2 * torch.pi * (grid - grid[0]) / (grid[-1] - grid[0])
        columns = [torch.ones_like(grid)]
        for k in range(1, harmonics + 1):
            columns.extend([(k * phase).sin(), (k * phase).cos()])
        return cls(grid, torch.stack(columns, dim=1))

    @classmethod
    @torch.no_grad()
    def fit_fpca(cls, grid: Tensor, train: Tensor, n_components: int) -> "FunctionalBasis":
        """Fit weighted PCA to complete [n,m] training curves and freeze the decoder."""
        root = _weights(grid).sqrt()
        _compatible(train, grid, grid.numel())
        if train.ndim != 2 or not train.numel() or not torch.isfinite(train).all():
            raise ValueError("FPCA needs complete finite training curves [n,m].")
        # Center relative to a training row so identical curves stay exactly rank zero.
        delta = train - train[0]
        offset = delta.mean(0)
        weighted = (delta - offset) * root
        if type(n_components) is not int or not 1 <= n_components <= torch.linalg.matrix_rank(
            weighted
        ):
            raise ValueError("Requested modes exceed the centered training rank or are invalid.")
        reducer = OutputPCAReducer(n_components, center=False).fit(weighted)
        return cls(grid.detach().clone(), reducer.components / root[:, None], train[0] + offset)

    @property
    def input_dim(self) -> int:
        """Original grid width for linear posterior restoration."""
        return self.matrix.size(0)

    @property
    def output_dim(self) -> int:
        """Number of coefficient outputs."""
        return self.matrix.size(1)

    def restore_posterior(self, posterior: GPyTorchPosterior) -> LinearOutputPosterior:
        """Decode exact Gaussian coefficients, including correlated tasks."""
        if type(posterior) is not GPyTorchPosterior:
            raise NotImplementedError("Use an exact GPyTorchPosterior for coefficient restoration.")
        _compatible(posterior.mean, self.grid, self.output_dim)
        return LinearOutputPosterior(posterior, self, self.matrix.T)

    @property
    def gram(self) -> Tensor:
        """Quadrature approximation of the physical L2 inner products."""
        return self.matrix.T @ (_weights(self.grid)[:, None] * self.matrix)

    def transform(
        self, values: Tensor, *, mask: Tensor | None = None, ridge: float = 0.0
    ) -> Tensor:
        """Solve weighted least squares on [...,m], omitting masked residuals."""
        _compatible(values, self.grid, self.grid.numel())
        if not math.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and nonnegative.")
        if mask is None:
            mask = torch.ones_like(values, dtype=torch.bool)
        if mask.shape != values.shape or mask.dtype != torch.bool or mask.device != values.device:
            raise ValueError("Expected matching boolean mask.")
        if not mask.any(-1).all() or not torch.isfinite(values[mask]).all():
            raise ValueError("Each curve needs finite observations.")
        scale = _weights(self.grid).sqrt()
        a = self.matrix * scale[:, None]
        b = torch.where(mask, values - self.mean, 0.0) * scale
        if not mask.all():
            a = a * mask.unsqueeze(-1)
        rank = a.size(-1)
        if ridge:
            eye = torch.eye(rank, device=a.device, dtype=a.dtype) * math.sqrt(ridge)
            a = torch.cat((a, eye.expand(*a.shape[:-2], rank, rank)), -2)
            b = torch.cat((b, b.new_zeros(*b.shape[:-1], rank)), -1)
        elif (torch.linalg.matrix_rank(a) < rank).any():
            raise ValueError("Rank deficient design. Reduce the basis or use positive ridge.")
        q, r = torch.linalg.qr(a, mode="reduced")
        rhs = q.transpose(-1, -2) @ b.unsqueeze(-1)
        return torch.linalg.solve_triangular(r, rhs, upper=True).squeeze(-1)

    def inverse_transform(self, coefficients: Tensor) -> Tensor:
        """Decode [...,r] coefficients into [...,m] physical values."""
        _compatible(coefficients, self.grid, self.matrix.size(1))
        return self.mean + coefficients @ self.matrix.T

    def state_dict(self) -> dict[str, Tensor]:
        """Snapshot the exact grid, center and decoder, independent of the training set."""
        return {key: getattr(self, key).detach().clone() for key in ("grid", "matrix", "mean")}

    @classmethod
    def from_state_dict(cls, state: dict[str, Tensor]) -> "FunctionalBasis":
        """Restore a fitted or analytic basis without recomputing its orientation."""
        if set(state) != {"grid", "matrix", "mean"}:
            raise ValueError("Incomplete or unknown basis state.")
        return cls(**state)
