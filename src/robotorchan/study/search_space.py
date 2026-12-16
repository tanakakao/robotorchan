"""Named continuous, integer and categorical search-space definitions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType

import torch

from robotorchan.optim.domains.variable_space import MixedVariableSpace


def _finite(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _validate_bounds(lower: float, upper: float) -> None:
    if not all(_finite(v) for v in (lower, upper)):
        raise ValueError("Bounds must be finite numbers.")
    if lower >= upper:
        raise ValueError("Lower bound must be smaller than upper.")


@dataclass(frozen=True, slots=True)
class Continuous:
    """A continuous parameter with strictly increasing finite bounds."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        _validate_bounds(self.lower, self.upper)


@dataclass(frozen=True, slots=True)
class Integer:
    """An ordered integer parameter with inclusive endpoints."""

    lower: int
    upper: int

    def __post_init__(self) -> None:
        _validate_bounds(self.lower, self.upper)
        if not all(float(v).is_integer() for v in (self.lower, self.upper)):
            raise ValueError("Integer endpoints must be integral.")


@dataclass(frozen=True, slots=True)
class Categorical:
    """An unordered set of distinct finite numeric category codes."""

    values: Sequence[float]

    def __post_init__(self) -> None:
        values = tuple(self.values)
        if len(values) < 2 or not all(_finite(v) for v in values):
            raise ValueError("Categorical requires at least two finite numeric values.")
        normalized = tuple(float(v) for v in values)
        if len(set(normalized)) != len(normalized):
            raise ValueError("Categorical values must be unique.")
        object.__setattr__(self, "values", normalized)


ParameterDefinition = tuple[float, float] | Continuous | Integer | Categorical


@dataclass(frozen=True, slots=True)
class SearchSpace:
    """Named bounds with optional typed variable definitions.

    Legacy pairs remain numeric bounds and can be refined by an explicit
    MixedVariableSpace. Typed definitions are authoritative.
    """

    bounds: Mapping[str, ParameterDefinition]
    definitions: Mapping[str, Continuous | Integer | Categorical] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        normalized = {}
        definitions = {}
        for name, pair in self.bounds.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Parameter names must be nonempty strings.")
            if isinstance(pair, (Continuous, Integer, Categorical)):
                definitions[name] = pair
                if isinstance(pair, Categorical):
                    lower, upper = min(pair.values), max(pair.values)
                else:
                    lower, upper = pair.lower, pair.upper
            else:
                if len(pair) != 2:
                    raise ValueError(f"Bounds for {name!r} must contain two values.")
                lower, upper = pair
            _validate_bounds(lower, upper)
            normalized[name] = (float(lower), float(upper))
        if not normalized:
            raise ValueError("Search space must contain at least one parameter.")
        object.__setattr__(self, "bounds", MappingProxyType(normalized))
        object.__setattr__(self, "definitions", MappingProxyType(definitions))

    def resolve_variable_space(
        self, variable_space: MixedVariableSpace | None = None
    ) -> MixedVariableSpace | None:
        """Resolve discrete metadata in the Study's CPU float64 coordinates.

        Explicit bounds must match at their supplied precision. The named
        Study bounds remain authoritative; no approximate domain matching.
        """
        bounds = torch.tensor(list(self.bounds.values()), dtype=torch.double).T
        integers = []
        categories = {}
        if variable_space is not None:
            if not torch.equal(variable_space.bounds, bounds.to(variable_space.bounds)):
                raise ValueError("variable_space bounds must match Study bounds.")
            integers = list(variable_space.integer_dims)
            categories = dict(variable_space.categorical_values or {})
        for dim, name in enumerate(self.bounds):
            definition = self.definitions.get(name)
            if definition is None:
                continue
            if variable_space is not None:
                compatible = (
                    (
                        isinstance(definition, Continuous)
                        and dim not in integers
                        and dim not in categories
                    )
                    or (isinstance(definition, Integer) and dim in integers)
                    or (
                        isinstance(definition, Categorical)
                        and dim in categories
                        and set(definition.values) == set(categories[dim])
                    )
                )
                if not compatible:
                    raise ValueError(f"variable_space conflicts with typed parameter {name!r}.")
            elif isinstance(definition, Integer):
                integers.append(dim)
            elif isinstance(definition, Categorical):
                categories[dim] = definition.values
        if variable_space is not None:
            if (
                variable_space.bounds.dtype == bounds.dtype
                and variable_space.bounds.device == bounds.device
            ):
                return variable_space
            return MixedVariableSpace(bounds, tuple(integers), categories)
        if not integers and not categories:
            return None
        return MixedVariableSpace(bounds, tuple(integers), categories)

    def validate(self, params: Mapping[str, float]) -> None:
        """Validate a complete candidate against bounds and typed domains."""
        if set(params) != set(self.bounds):
            raise ValueError("Trial parameters must match the search-space names.")
        for name, value in params.items():
            lower, upper = self.bounds[name]
            if not _finite(value) or not lower <= value <= upper:
                raise ValueError(f"Parameter {name!r} is outside its finite bounds.")
            definition = self.definitions.get(name)
            if isinstance(definition, Integer) and not float(value).is_integer():
                raise ValueError(f"Parameter {name!r} must be an integer.")
            if isinstance(definition, Categorical) and value not in definition.values:
                raise ValueError(f"Parameter {name!r} must be an allowed categorical value.")
