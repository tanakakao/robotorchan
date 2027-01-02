"""Small, immutable, renderer-independent plotting records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import pairwise
from math import isfinite


@dataclass(frozen=True, slots=True)
class PlotSeries:
    """Line intervals or scatter coordinates with optional symmetric error widths."""

    name: str
    x: tuple[float, ...]
    y: tuple[float, ...]
    kind: str = "line"
    lower: tuple[float, ...] | None = None
    upper: tuple[float, ...] | None = None
    interval_label: str | None = None
    x_error: tuple[float, ...] | None = None
    y_error: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("x", "y", "lower", "upper", "x_error", "y_error"):
            values = getattr(self, name)
            if values is not None:
                values = tuple(float(value) for value in values)
                if not all(isfinite(value) for value in values):
                    raise ValueError("Plot coordinates must be finite.")
                object.__setattr__(self, name, values)
        if not self.name or self.kind not in ("line", "scatter"):
            raise ValueError("A named line or scatter series is required.")
        if not self.x or len(self.x) != len(self.y):
            raise ValueError("Coordinates must be nonempty aligned vectors.")
        for errors in (self.x_error, self.y_error):
            if errors is not None and (
                self.kind != "scatter"
                or len(errors) != len(self.x)
                or any(error < 0 for error in errors)
            ):
                raise ValueError("Scatter errors must be aligned and nonnegative.")
        if (self.lower is None) != (self.upper is None):
            raise ValueError("Both interval bounds are required.")
        if self.lower is None:
            if self.interval_label is not None:
                raise ValueError("An interval label requires bounds.")
            return
        if self.kind != "line" or len(self.lower) != len(self.x):
            raise ValueError("Intervals require aligned line coordinates.")
        if len(self.upper) != len(self.x):
            raise ValueError("Intervals require aligned line coordinates.")
        if any(lo > hi for lo, hi in zip(self.lower, self.upper, strict=True)):
            raise ValueError("Interval lower bounds must not exceed upper bounds.")
        if any(a >= b for a, b in pairwise(self.x)):
            raise ValueError("Interval coordinates must be strictly increasing.")


@dataclass(frozen=True, slots=True)
class PlotData:
    """Reusable numerical results, independent of any rendering dependency."""

    series: tuple[PlotSeries, ...]
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "series", tuple(self.series))
        if not self.series or not all(isinstance(item, PlotSeries) for item in self.series):
            raise ValueError("At least one PlotSeries is required.")
        if len({item.name for item in self.series}) != len(self.series):
            raise ValueError("PlotSeries names must be unique.")

    def to_dict(self) -> dict:
        """Return JSON-compatible values, including interval semantics."""
        data = asdict(self)
        for item in data["series"]:
            for key in ("x_error", "y_error"):
                if item[key] is None:
                    del item[key]
        return data
