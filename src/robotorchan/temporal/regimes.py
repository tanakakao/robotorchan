"""Positive-semidefinite time-gated covariance for changing regimes."""

import math
from collections.abc import Sequence
from itertools import pairwise

import torch
from gpytorch.constraints import Positive
from gpytorch.kernels import Kernel
from torch import Tensor, nn


class ChangePointKernel(Kernel):
    """Blend two independent GP regimes using a sigmoid or a hard time gate.

    Child kernels consume the full input and may select their own active
    dimensions. Location and width use the same coordinate units as time.
    Width is strictly positive; hard gates cannot learn their location by
    gradient optimization. A shared covariance can be added outside this kernel.
    """

    def __init__(
        self,
        before: Kernel,
        after: Kernel,
        *,
        location: float,
        width: float = 0.1,
        time_dim: int = 0,
        hard: bool = False,
        learn_location: bool = True,
        learn_width: bool = True,
    ) -> None:
        super().__init__()
        if type(time_dim) is not int or time_dim < 0:
            raise ValueError("time_dim must be a nonnegative column index")
        if not math.isfinite(location):
            raise ValueError("location must be finite")
        if not math.isfinite(width) or width <= 0:
            raise ValueError("width must be finite and positive")
        if hard and (learn_location or learn_width):
            raise ValueError("hard gates require fixed location and width")
        self.before = before
        self.after = after
        self.time_dim = time_dim
        self.hard = hard
        self.register_parameter(
            "location", nn.Parameter(torch.tensor(float(location)), requires_grad=learn_location)
        )
        self.register_parameter(
            "raw_width", nn.Parameter(torch.zeros(()), requires_grad=learn_width)
        )
        self.register_constraint("raw_width", Positive())
        self.initialize(
            raw_width=self.raw_width_constraint.inverse_transform(self.raw_width.new_tensor(width))
        )

    @property
    def width(self) -> Tensor:
        """Positive transition scale in time units."""
        return self.raw_width_constraint.transform(self.raw_width)

    def regime_weights(self, x: Tensor) -> Tensor:
        """Return before/after weights with shape (..., n, 2)."""
        if x.shape[-1] <= self.time_dim:
            raise ValueError("time_dim exceeds input dimension")
        t = x[..., self.time_dim]
        if self.hard:
            right = (t >= self.location).to(t)
        else:
            right = ((t - self.location) / self.width).sigmoid()
        return torch.stack((1 - right, right), dim=-1)

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        """Evaluate weighted child covariances; weights multiply at both points."""
        a = self.regime_weights(x1)
        b = self.regime_weights(x2)
        return _weighted_covariance((self.before, self.after), x1, x2, a, b, diag, **params)


class ChangeWindowKernel(Kernel):
    """Blend an independent temporary regime with a background GP.

    The fixed interval is [start, end) in hard mode; smooth mode uses a product
    of two sigmoid gates. Width and boundaries are fixed, while child kernels
    retain their native trainable parameters.
    """

    def __init__(
        self,
        background: Kernel,
        inside: Kernel,
        *,
        start: float,
        end: float,
        width: float = 0.1,
        time_dim: int = 0,
        hard: bool = False,
    ) -> None:
        super().__init__()
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError("start and end must be finite and strictly ordered")
        if not math.isfinite(width) or width <= 0:
            raise ValueError("width must be finite and positive")
        if type(time_dim) is not int or time_dim < 0:
            raise ValueError("time_dim must be a nonnegative column index")
        self.background = background
        self.inside = inside
        self.time_dim = time_dim
        self.hard = hard
        self.register_buffer("start", torch.tensor(float(start)))
        self.register_buffer("end", torch.tensor(float(end)))
        self.register_buffer("width", torch.tensor(float(width)))

    def regime_weights(self, x: Tensor) -> Tensor:
        """Return background/inside weights with shape (..., n, 2)."""
        if x.shape[-1] <= self.time_dim:
            raise ValueError("time_dim exceeds input dimension")
        t = x[..., self.time_dim]
        if self.hard:
            inside = ((t >= self.start) & (t < self.end)).to(t)
        else:
            inside = ((t - self.start) / self.width).sigmoid()
            inside = inside * ((self.end - t) / self.width).sigmoid()
        return torch.stack((1 - inside, inside), dim=-1)

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        """Evaluate the windowed covariance."""
        a = self.regime_weights(x1)
        b = self.regime_weights(x2)
        return _weighted_covariance((self.background, self.inside), x1, x2, a, b, diag, **params)


def _weighted_covariance(
    children: Sequence[Kernel],
    x1: Tensor,
    x2: Tensor,
    a: Tensor,
    b: Tensor,
    diag: bool,
    **params,
) -> Tensor:
    terms = []
    for i, child in enumerate(children):
        value = child(x1, x2, diag=diag, **params)
        if diag:
            term = value * a[..., i] * b[..., i]
        else:
            term = value.to_dense() * a[..., i].unsqueeze(-1) * b[..., i].unsqueeze(-2)
        terms.append(term)
    return torch.stack(torch.broadcast_tensors(*terms)).sum(dim=0)


class MultiRegimeKernel(Kernel):
    """Independent GP regimes on ordered time intervals.

    Fixed boundaries and a common positive width ensure ordered sigmoid
    gates and nonnegative weights summing to one. In hard mode the right
    interval owns each boundary. Child kernels receive full input coordinates.
    """

    def __init__(
        self,
        kernels: Sequence[Kernel],
        *,
        boundaries: Sequence[float],
        width: float = 0.1,
        time_dim: int = 0,
        hard: bool = False,
    ) -> None:
        super().__init__()
        if len(boundaries) < 1 or len(kernels) != len(boundaries) + 1:
            raise ValueError("one more kernel than boundaries is required")
        if any(not math.isfinite(v) for v in boundaries):
            raise ValueError("boundaries must be finite")
        if any(b <= a for a, b in pairwise(boundaries)):
            raise ValueError("boundaries must be strictly increasing")
        if not math.isfinite(width) or width <= 0:
            raise ValueError("width must be finite and positive")
        if type(time_dim) is not int or time_dim < 0:
            raise ValueError("time_dim must be a nonnegative column index")
        self.regimes = nn.ModuleList(kernels)
        self.time_dim = time_dim
        self.hard = hard
        self.register_buffer("boundaries", torch.tensor(boundaries, dtype=torch.double))
        self.register_buffer("width", torch.tensor(width, dtype=torch.double))

    def regime_weights(self, x: Tensor) -> Tensor:
        """Return ordered interval weights of shape (..., n, number of regimes)."""
        if x.shape[-1] <= self.time_dim:
            raise ValueError("time_dim exceeds input dimension")
        delta = x[..., self.time_dim, None] - self.boundaries.to(x)
        gates = (delta >= 0).to(x) if self.hard else (delta / self.width.to(x)).sigmoid()
        return torch.cat(
            (1 - gates[..., :1], gates[..., :-1] - gates[..., 1:], gates[..., -1:]),
            dim=-1,
        )

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        """Evaluate the weighted sum of child covariances."""
        a = self.regime_weights(x1)
        b = self.regime_weights(x2)
        return _weighted_covariance(self.regimes, x1, x2, a, b, diag, **params)
