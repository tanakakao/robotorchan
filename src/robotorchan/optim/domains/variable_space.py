"""Mixed-variable search-space contract for candidate optimizers.

The contract describes public/raw candidate coordinates and is independent of
surrogate-model categorical kernels and numerical optimizer backends.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import ceil, floor, prod

import torch
from torch import Tensor


@dataclass(frozen=True)
class MixedVariableSpace:
    """Describe continuous, integer, and categorical candidate dimensions."""

    bounds: Tensor
    integer_dims: tuple[int, ...] = ()
    categorical_values: Mapping[int, Sequence[float]] | None = None

    def __post_init__(self) -> None:
        bounds = self.bounds
        if bounds.ndim != 2 or bounds.shape[0] != 2 or bounds.shape[1] < 1:
            raise ValueError("bounds must have shape [2, d] with d >= 1.")
        if not bounds.is_floating_point():
            raise TypeError("bounds must use a floating dtype.")
        if not torch.isfinite(bounds).all():
            raise ValueError("bounds must contain only finite values.")
        if not torch.all(bounds[0] < bounds[1]):
            raise ValueError("Every lower bound must be strictly below its upper bound.")

        integer_dims = tuple(self.integer_dims)
        categories = dict(self.categorical_values or {})
        d = bounds.shape[-1]
        structured_dims = integer_dims + tuple(categories)
        if len(structured_dims) != len(set(structured_dims)):
            raise ValueError(
                "Each dimension must have exactly one continuous, integer, or categorical owner."
            )
        if any(dim < 0 or dim >= d for dim in structured_dims):
            raise ValueError("Variable dimensions must lie within the input dimension.")

        for dim in integer_dims:
            lower = torch.ceil(bounds[0, dim])
            upper = torch.floor(bounds[1, dim])
            if lower > upper:
                raise ValueError(f"Integer dimension {dim} has no legal value within its bounds.")

        normalized_categories: dict[int, tuple[float, ...]] = {}
        for dim, values in categories.items():
            values_tuple = tuple(float(value) for value in values)
            if not values_tuple:
                raise ValueError(f"categorical_values[{dim}] must not be empty.")
            if len(values_tuple) != len(set(values_tuple)):
                raise ValueError(f"categorical_values[{dim}] must contain unique values.")
            values_tensor = torch.as_tensor(
                values_tuple,
                dtype=bounds.dtype,
                device=bounds.device,
            )
            if not torch.isfinite(values_tensor).all():
                raise ValueError(f"categorical_values[{dim}] must contain finite values.")
            if torch.any(values_tensor < bounds[0, dim]) or torch.any(
                values_tensor > bounds[1, dim]
            ):
                raise ValueError(f"categorical_values[{dim}] must lie within bounds.")
            normalized_categories[dim] = values_tuple

        object.__setattr__(self, "bounds", bounds.detach().clone())
        object.__setattr__(self, "integer_dims", integer_dims)
        object.__setattr__(self, "categorical_values", normalized_categories)

    def matches_bounds(self, bounds: Tensor) -> bool:
        """Check identical coordinates, dtype and device without implicit conversion."""
        return (
            self.bounds.dtype == bounds.dtype
            and self.bounds.device == bounds.device
            and torch.equal(self.bounds, bounds)
        )

    @property
    def input_dim(self) -> int:
        """Number of public candidate dimensions."""
        return self.bounds.shape[-1]

    @property
    def categorical_dims(self) -> tuple[int, ...]:
        """Categorical dimensions in insertion order."""
        return tuple(self.categorical_values or {})

    @property
    def continuous_dims(self) -> tuple[int, ...]:
        """Dimensions with ordinary continuous semantics."""
        structured = set(self.integer_dims) | set(self.categorical_dims)
        return tuple(dim for dim in range(self.input_dim) if dim not in structured)

    @property
    def is_mixed(self) -> bool:
        """Whether more than one variable kind is present."""
        kinds = (
            bool(self.continuous_dims),
            bool(self.integer_dims),
            bool(self.categorical_dims),
        )
        return sum(kinds) > 1

    def validate_fixed_features(
        self,
        fixed_features: Mapping[int, float | Tensor] | None,
    ) -> None:
        """Validate fixed values against variable-space semantics."""
        if not fixed_features:
            return
        for dim, raw_value in fixed_features.items():
            if dim < 0 or dim >= self.input_dim:
                raise ValueError(f"fixed_features dimension {dim} is out of range.")
            value = torch.as_tensor(
                raw_value,
                dtype=self.bounds.dtype,
                device=self.bounds.device,
            )
            if value.numel() != 1 or not torch.isfinite(value).all():
                raise ValueError(f"fixed_features[{dim}] must be one finite scalar.")
            scalar = value.reshape(())
            if scalar < self.bounds[0, dim] or scalar > self.bounds[1, dim]:
                raise ValueError(f"fixed_features[{dim}] must lie within bounds.")
            if dim in self.integer_dims and scalar != torch.round(scalar):
                raise ValueError(f"fixed_features[{dim}] must be an integer value.")
            if dim in self.categorical_dims:
                allowed = torch.as_tensor(
                    self.categorical_values[dim],
                    dtype=self.bounds.dtype,
                    device=self.bounds.device,
                )
                if not torch.any(scalar == allowed):
                    raise ValueError(
                        f"fixed_features[{dim}] must be one of the categorical values."
                    )


def enumerate_discrete_features(
    space: MixedVariableSpace,
    *,
    fixed_features: Mapping[int, float | Tensor] | None = None,
    max_combinations: int = 1024,
) -> list[dict[int, float]]:
    """Enumerate legal discrete assignments after applying fixed coordinates.

    Check cardinality before materializing the Cartesian product. Continuous
    fixed features are merged by the caller, not enumerated here.
    """
    if type(max_combinations) is not int or max_combinations < 1:
        raise ValueError("max_combinations must be a positive integer.")
    space.validate_fixed_features(fixed_features)
    fixed = dict(fixed_features or {})
    dims = sorted(set(space.integer_dims) | set(space.categorical_dims))
    choices = []
    counts = []
    for dim in dims:
        if dim in fixed:
            values = (float(fixed[dim]),)
            count = 1
        elif dim in space.integer_dims:
            lower = ceil(float(space.bounds[0, dim]))
            upper = floor(float(space.bounds[1, dim]))
            values = range(lower, upper + 1)
            count = upper - lower + 1
        else:
            values = space.categorical_values[dim]
            count = len(values)
        choices.append(values)
        counts.append(count)
    cardinality = prod(counts)
    if cardinality > max_combinations:
        raise ValueError(
            f"Automatic discrete enumeration requires {cardinality} combinations, "
            f"exceeding max_combinations={max_combinations}. "
            "Supply fixed_features_list, increase the limit, or choose another optimizer."
        )
    return [dict(zip(dims, map(float, values), strict=True)) for values in product(*choices)]


def resolve_categorical_assignments(
    bounds: Tensor,
    *,
    categorical_values: Mapping[int, Sequence[float]] | None = None,
    cat_dims: Sequence[int] | None = None,
    fixed_features_list: list[dict[int, float]] | None = None,
    observations: Tensor | None = None,
) -> tuple[list[int] | None, list[dict[int, float]] | None]:
    """Resolve a categorical vocabulary or explicit joint assignments.

    Preserve restricted joint assignments rather than expanding them to a
    Cartesian product. The vocabulary shortcut uses the existing bounded
    discrete enumeration. Observation membership is checked in its dtype.
    """
    if categorical_values is not None:
        if cat_dims is not None or fixed_features_list is not None:
            raise ValueError("Specify categorical_values or cat_dims and fixed_features_list.")
        space = MixedVariableSpace(bounds, categorical_values=categorical_values)
        if not space.categorical_dims:
            raise ValueError("categorical_values must not be empty.")
        cat_dims = sorted(space.categorical_dims)
        fixed_features_list = enumerate_discrete_features(space)
    if (cat_dims is None) != (fixed_features_list is None):
        raise ValueError("cat_dims and fixed_features_list must be provided together")
    if cat_dims is None:
        return None, None
    dims = list(cat_dims)
    if not dims or len(set(dims)) != len(dims):
        raise ValueError("cat_dims must contain unique categorical dimensions")
    if any(type(dim) is not int or not 0 <= dim < bounds.shape[1] for dim in dims):
        raise ValueError("cat_dims must be valid input dimensions")
    if not fixed_features_list or any(
        set(features) != set(dims) for features in fixed_features_list
    ):
        raise ValueError("fixed_features_list must specify every categorical dimension")
    space = MixedVariableSpace(bounds)
    for features in fixed_features_list:
        space.validate_fixed_features(features)
    if observations is not None:
        assignments = observations.new_tensor(
            [[features[dim] for dim in dims] for features in fixed_features_list]
        )
        matches = (observations[:, None, dims] == assignments).all(dim=-1)
        if not matches.any(dim=-1).all():
            raise ValueError("target_x contains unsupported categorical assignments")
    return dims, fixed_features_list
