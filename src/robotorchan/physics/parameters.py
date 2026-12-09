"""Physical scalar parameters using GPyTorch constraints and priors."""

import math

import torch
from gpytorch.constraints import GreaterThan, Interval, LessThan
from gpytorch.module import Module
from gpytorch.priors import Prior
from torch import Tensor, nn


class PhysicalParameter(Module):
    """Fixed or learnable scalar in physical units.

    Finite bounds are open for trainable parameters. Priors are on the
    transformed physical value, not on its unconstrained representation.
    """

    def __init__(
        self,
        initial: float | Tensor,
        *,
        trainable: bool = False,
        lower: float | None = None,
        upper: float | None = None,
        prior: Prior | None = None,
    ) -> None:
        super().__init__()
        value = torch.as_tensor(initial).detach().clone()
        if not value.is_floating_point():
            value = value.to(torch.get_default_dtype())
        if value.ndim != 0 or not torch.isfinite(value):
            raise ValueError("A physical parameter must be a finite scalar.")
        if lower is not None and not math.isfinite(lower):
            raise ValueError("Lower bound must be finite.")
        if upper is not None and not math.isfinite(upper):
            raise ValueError("Upper bound must be finite.")
        if lower is not None and upper is not None and lower >= upper:
            raise ValueError("Lower bound must be smaller than upper bound.")
        if (lower is not None and value <= lower) or (upper is not None and value >= upper):
            raise ValueError("Initial value must lie strictly inside its bounds.")
        if prior is not None and not trainable:
            raise ValueError("A prior requires a trainable parameter.")
        if trainable:
            self.register_parameter("raw_value", nn.Parameter(value))
        else:
            self.register_buffer("raw_value", value)
        if lower is not None and upper is not None:
            constraint = Interval(lower, upper)
        elif lower is not None:
            constraint = GreaterThan(lower)
        elif upper is not None:
            constraint = LessThan(upper)
        else:
            constraint = None
        if constraint is not None:
            # GPyTorch's constraint registration expects a Parameter. For a
            # fixed value the bounds were already validated; keep physical units.
            if trainable:
                self.register_constraint("raw_value", constraint.to(value))
                self.set_value(value)
        if prior is not None:
            self.register_prior("physical_prior", prior, self._prior_value, self._set_prior_value)

    @staticmethod
    def _prior_value(module: "PhysicalParameter") -> Tensor:
        return module.value

    @staticmethod
    def _set_prior_value(module: "PhysicalParameter", value: Tensor) -> None:
        module.set_value(value)

    @property
    def value(self) -> Tensor:
        constraint = getattr(self, "raw_value_constraint", None)
        return self.raw_value if constraint is None else constraint.transform(self.raw_value)

    def set_value(self, value: float | Tensor) -> None:
        """Set a trainable physical value without replacing its parameter."""
        if not isinstance(self.raw_value, nn.Parameter):
            raise ValueError("Fixed physical parameters cannot be reassigned.")
        target = torch.as_tensor(value).to(self.raw_value)
        if target.ndim != 0 or not torch.isfinite(target):
            raise ValueError("A physical parameter must be a finite scalar.")
        constraint = getattr(self, "raw_value_constraint", None)
        raw = target if constraint is None else constraint.inverse_transform(target)
        if not torch.isfinite(raw):
            raise ValueError("Value must lie strictly inside its bounds.")
        with torch.no_grad():
            self.raw_value.copy_(raw)

    def forward(self) -> Tensor:
        return self.value
