"""Sample-wise scalar utilities for curves on physical grids."""

import math

import torch
from botorch.acquisition.multi_objective.objective import MCMultiOutputObjective
from botorch.acquisition.objective import MCAcquisitionObjective
from torch import Tensor

from robotorchan.functional.data import FunctionalData
from robotorchan.objectives.chance import ChanceConstraint
from robotorchan.physics.integral import trapezoid_weights


def _quadrature(grid: Tensor, band: Tensor | None) -> Tensor:
    weights = trapezoid_weights(grid)
    if band is None:
        return weights
    if band.ndim == 1:
        band = band.unsqueeze(0)
    if band.ndim != 2 or not band.numel() or band.size(-1) != 2:
        raise ValueError("Expected band [2] or ordered disjoint bands [b,2].")
    lo, hi = band.unbind(-1)
    if (lo >= hi).any() or (lo[1:] < hi[:-1]).any() or lo[0] < grid[0] or hi[-1] > grid[-1]:
        raise ValueError("Bands must be ordered, non-overlapping and within the grid.")
    # Integrate the linear interpolant of the nodal integrand over clipped cells.
    left = grid[:-1]
    h = grid.diff()
    a = ((lo[:, None] - left) / h).clamp(0, 1)
    b = ((hi[:, None] - left) / h).clamp(0, 1)
    length = (b - a) * h
    right = length * (a + b) / 2
    zero = grid.new_zeros(1)
    return torch.cat(((length - right).sum(0), zero)) + torch.cat((zero, right.sum(0)))


class CurveObjective(MCAcquisitionObjective):
    """Score [...,q,m*c] draws in node-major order for maximization.

    Losses (ise, l1, rmse, energy, roughness, violation) are negated.
    Area, peak_height and peak_position are positive-direction quantities.
    Supply explicit channel_weights [c] for multiple channels. Target and
    envelope tensors use [m,c] or [m] for one channel.
    """

    def __init__(
        self,
        grid: Tensor,
        target: Tensor | None = None,
        *,
        metric: str = "ise",
        weights: Tensor | None = None,
        channel_weights: Tensor | None = None,
        band: Tensor | None = None,
        lower: Tensor | None = None,
        upper: Tensor | None = None,
        temperature: float | None = None,
    ) -> None:
        super().__init__()
        if grid.ndim != 1:
            raise ValueError("Expected a one-dimensional grid.")
        losses = {"ise", "l1", "rmse"}
        integrated = losses | {"area", "energy", "violation"}
        if metric not in integrated | {"peak_height", "peak_position", "roughness"}:
            raise ValueError("Unknown curve metric.")
        if (target is not None) != (metric in losses):
            raise ValueError("Only ise, l1 and rmse require a target.")
        if (lower is not None or upper is not None) != (metric == "violation"):
            raise ValueError("Only violation accepts and requires lower or upper bounds.")
        if metric not in integrated and (weights is not None or band is not None):
            raise ValueError("Band and node weights apply only to integrated metrics.")
        if temperature is not None and (
            metric != "peak_position" or not math.isfinite(temperature) or temperature <= 0
        ):
            raise ValueError("Only peak_position accepts a finite positive temperature.")
        for v in (target, weights, channel_weights, band, lower, upper):
            if v is not None and (
                v.dtype != grid.dtype or v.device != grid.device or not torch.isfinite(v).all()
            ):
                raise ValueError("Expected finite tensors matching grid dtype and device.")
        quad = _quadrature(grid, band)
        if weights is not None:
            if weights.shape != grid.shape or (weights < 0).any():
                raise ValueError("Expected nonnegative node weights [m].")
            quad = quad * weights
        if quad.sum() <= 0:
            raise ValueError("Integrated weight must be positive.")
        channels = grid.new_ones(1) if channel_weights is None else channel_weights
        if channels.ndim != 1 or (channels < 0).any() or not (channels > 0).any():
            raise ValueError("Expected nonnegative channel weights with positive sum.")
        self.metric = metric
        self.temperature = temperature
        self.metadata = None
        self.register_buffer("grid", grid.detach().clone())
        self.register_buffer("quadrature", quad.detach().clone())
        self.register_buffer("channel_weights", channels.detach().clone())
        for name, value in (("target", target), ("lower", lower), ("upper", upper)):
            if value is not None:
                if value.ndim == 1:
                    value = value[:, None]
                if value.shape != (grid.numel(), channels.numel()):
                    raise ValueError(f"{name} must have shape [m,c] matching channel weights.")
                value = value.detach().clone()
            self.register_buffer(name, value)
        if self.lower is not None and self.upper is not None and (self.lower > self.upper).any():
            raise ValueError("Lower bound exceeds upper bound.")

    @classmethod
    def from_target(cls, target: FunctionalData, **kwargs) -> "CurveObjective":
        """Capture one complete target with metadata for score_data."""
        if target.values.size(0) != 1 or not target.mask.all():
            raise ValueError("Expected one complete target curve.")
        obj = cls(target.grid, target.values[0], **kwargs)
        obj.metadata = (target.domain, target.grid_unit, target.channels, target.units)
        return obj

    def score_data(self, data: FunctionalData) -> Tensor:
        """Score complete observations with matching coordinates and declared units."""
        if self.metadata is not None and self.metadata != (
            data.domain,
            data.grid_unit,
            data.channels,
            data.units,
        ):
            raise ValueError("Incompatible domain, channels or units.")
        if not data.mask.all() or not torch.equal(self.grid, data.grid):
            raise ValueError("Expected complete observations on the objective grid.")
        return self(data.values.flatten(-2))

    def _curves(self, samples: Tensor) -> Tensor:
        m, c = self.grid.numel(), self.channel_weights.numel()
        if (
            samples.ndim < 2
            or samples.size(-1) != m * c
            or samples.dtype != self.grid.dtype
            or samples.device != self.grid.device
        ):
            raise ValueError("Expected samples [...,q,m*c] matching the grid dtype and device.")
        return samples.unflatten(-1, (m, c))

    def _residual(self, y: Tensor) -> Tensor:
        if self.lower is None and self.upper is None:
            raise ValueError("Specify a violation objective for an envelope residual.")
        if self.lower is None:
            return y - self.upper
        if self.upper is None:
            return self.lower - y
        return torch.maximum(self.lower - y, y - self.upper)

    def band_residual(self, samples: Tensor) -> Tensor:
        """Maximum signed violation across every grid node and channel, feasible if <= 0."""
        return self._residual(self._curves(samples)).amax(dim=(-2, -1))

    def band_chance_residual(
        self,
        samples: Tensor,
        max_probability: float,
        *,
        joint_batch: bool = False,
        temperature: float | None = None,
    ) -> Tensor:
        """Return posterior band violation frequency minus the allowed probability.

        Samples have shape [S,...,q,m*c] with one leading MC dimension.
        Reduce nodes and channels within a draw, optionally also reducing q.
        For temperature=None, equality to either band edge counts as feasible.
        """
        if samples.ndim < 3 or not samples.numel():
            raise ValueError("Expected nonempty joint draws [S,...,q,m*c].")
        if not torch.isfinite(samples).all():
            raise ValueError("Expected finite posterior draws.")
        residual = self.band_residual(samples)
        if joint_batch:
            residual = residual.amax(-1)
        risk = ChanceConstraint(0.0, max_probability, temperature=temperature)
        return risk(residual.movedim(0, -1))

    def forward(self, samples: Tensor, X: Tensor | None = None) -> Tensor:
        """Reduce only nodes and channels, preserving samples, batches and q."""
        del X
        y = self._curves(samples)
        w = self.quadrature[:, None]
        if self.metric == "peak_height":
            score = y.amax(-2)
        elif self.metric == "peak_position":
            if self.temperature is None:
                score = self.grid[y.argmax(-2)]
            else:
                logits = (y - y.amax(-2, keepdim=True)) / self.temperature
                score = (logits.softmax(-2) * self.grid[:, None]).sum(-2)
        elif self.metric == "roughness":
            score = -(y.diff(dim=-2).square() / self.grid.diff()[:, None]).sum(-2)
        elif self.metric == "rmse":
            score = -torch.linalg.vector_norm((y - self.target) * (w / w.sum()).sqrt(), dim=-2)
        else:
            if self.metric == "ise":
                values = -(y - self.target).square()
            elif self.metric == "l1":
                values = -(y - self.target).abs()
            elif self.metric == "energy":
                values = -y.square()
            elif self.metric == "violation":
                values = -self._residual(y).relu()
            else:
                values = y
            score = (values * w).sum(-2)
        return (score * self.channel_weights).sum(-1)


class CurveMultiObjective(MCMultiOutputObjective):
    """Stack two or more maximization utilities of the same joint curve draw."""

    def __init__(self, *objectives: CurveObjective) -> None:
        super().__init__()
        if len(objectives) < 2:
            raise ValueError("Supply at least two curve objectives.")
        first = objectives[0]
        for obj in objectives[1:]:
            if (
                obj.grid.dtype != first.grid.dtype
                or obj.grid.device != first.grid.device
                or not torch.equal(obj.grid, first.grid)
                or obj.channel_weights.shape != first.channel_weights.shape
            ):
                raise ValueError("Objectives must share a grid and channel layout.")
        self.objectives = torch.nn.ModuleList(objectives)

    def forward(self, samples: Tensor, X: Tensor | None = None) -> Tensor:
        """Preserve sample, t-batch and q dimensions, replacing nodes by utilities."""
        return torch.stack([obj(samples, X=X) for obj in self.objectives], dim=-1)
