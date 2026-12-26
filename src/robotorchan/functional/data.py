"""Validated curve observations and explicit piecewise-linear resampling."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import torch
from torch import Tensor

from robotorchan.physics.integral import trapezoid_weights


def _grid(grid: Tensor, reference: Tensor) -> None:
    if grid.ndim != 1 or grid.dtype != reference.dtype or grid.device != reference.device:
        raise ValueError("Expected grid [m] with the values' dtype and device.")
    trapezoid_weights(grid)


@dataclass(frozen=True, eq=False)
class FunctionalData:
    """A batch of curves on one shared, strictly increasing physical grid.

    Values have shape [n,m,c] or [n,m] for one channel. Optional observation
    masks (True means observed) and noise variances match the input values.
    Masked entries may be NaN. Metadata labels do not convert physical units.
    """

    grid: Tensor
    values: Tensor
    mask: Tensor | None = None
    noise_variance: Tensor | None = None
    domain: str = "t"
    grid_unit: str = ""
    channels: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    source: str = ""

    def __post_init__(self) -> None:
        y = self.values
        _grid(self.grid, y)
        if y.ndim not in (2, 3) or not y.numel() or y.shape[1] != self.grid.numel():
            raise ValueError("Expected nonempty values [n,m,c] or [n,m].")
        for name in ("values", "mask", "noise_variance"):
            item = getattr(self, name)
            if item is None:
                continue
            dtype = torch.bool if name == "mask" else y.dtype
            if item.shape != y.shape or item.device != y.device or item.dtype != dtype:
                raise ValueError(f"Invalid shape, device or dtype for {name}.")
            if y.ndim == 2:
                object.__setattr__(self, name, item.unsqueeze(-1))
        if self.mask is None:
            object.__setattr__(self, "mask", torch.ones_like(self.values, dtype=torch.bool))
        assert self.mask is not None
        if not torch.isfinite(self.values[self.mask]).all():
            raise ValueError("Observed values must be finite.")
        if self.noise_variance is not None:
            var = self.noise_variance[self.mask]
            if not torch.isfinite(var).all() or (var < 0).any():
                raise ValueError("Observed noise variance must be finite and nonnegative.")
        c = self.values.shape[-1]
        for labels in (self.channels, self.units):
            if not isinstance(labels, tuple) or len(labels) not in (0, c):
                raise ValueError("Provide one label per channel as a tuple.")
        if not all(
            isinstance(s, str)
            for s in (self.domain, self.grid_unit, self.source, *self.channels, *self.units)
        ):
            raise ValueError("Metadata must contain strings.")
        if len(set(self.channels)) != len(self.channels) or any(not s for s in self.channels):
            raise ValueError("Channel names must be nonempty and unique.")

    def integrate(self) -> Tensor:
        """Integrate complete curves in physical units, returning [n,c]."""
        if not self.mask.all():
            raise ValueError("Missing observations require explicit interpolation.")
        return (self.values * trapezoid_weights(self.grid)[None, :, None]).sum(1)

    def interpolate(self, grid: Tensor) -> Tensor:
        """Return estimates [n,k,c] without manufacturing observations or noise."""
        _grid(grid, self.values)
        rows = []
        for y, mask in zip(self.values, self.mask, strict=True):
            columns = []
            for values, observed in zip(y.T, mask.T, strict=True):
                x = self.grid[observed]
                if x.numel() < 2:
                    raise ValueError("Interpolation needs two observed nodes per channel.")
                if grid[0] < x[0] or grid[-1] > x[-1]:
                    raise ValueError("Extrapolation beyond observed support is disabled.")
                right = torch.searchsorted(x, grid.contiguous()).clamp(1, x.numel() - 1)
                left = right - 1
                weight = (grid - x[left]) / (x[right] - x[left])
                z = values[observed]
                columns.append(torch.lerp(z[left], z[right], weight))
            rows.append(torch.stack(columns, -1))
        return torch.stack(rows)

    def descriptor(self) -> dict[str, object]:
        """Return a JSON-compatible summary without embedding measurements."""
        return {
            "version": 1,
            "shape": list(self.values.shape),
            "dtype": str(self.values.dtype),
            "device": str(self.values.device),
            "domain": self.domain,
            "grid_unit": self.grid_unit,
            "channels": list(self.channels),
            "units": list(self.units),
            "source": self.source,
            "observed": int(self.mask.sum()),
            "has_noise_variance": self.noise_variance is not None,
        }

    def state_dict(self) -> dict[str, object]:
        """Snapshot tensors and unit metadata for torch.save."""
        state: dict[str, object] = {"version": 1}
        for field in fields(self):
            value = getattr(self, field.name)
            state[field.name] = value.detach().clone() if isinstance(value, Tensor) else value
        return state

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object]) -> "FunctionalData":
        """Validate a versioned snapshot before using it."""
        data = dict(state)
        if data.pop("version", None) != 1 or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("Unsupported functional data schema.")
        return cls(**data)


def resample_curves(curves: Sequence[FunctionalData], grid: Tensor) -> Tensor:
    """Align batches with individual grids, retaining input order and channel units."""
    if not curves:
        raise ValueError("At least one curve is required.")
    first = curves[0]
    for curve in curves:
        if (curve.domain, curve.grid_unit, curve.channels, curve.units, curve.values.size(-1)) != (
            first.domain,
            first.grid_unit,
            first.channels,
            first.units,
            first.values.size(-1),
        ):
            raise ValueError("Incompatible domain, channels or units.")
    return torch.cat([curve.interpolate(grid) for curve in curves])
