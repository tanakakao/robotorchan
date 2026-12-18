"""Physical trajectory mean on a fixed integration grid."""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from robotorchan.physics.equation_learning.dynamics import physical_rollout


class PhysicalTrajectory(nn.Module):
    """Evaluate a scalar state component on a fixed physical time domain.

    Integrate once per forward call on a fixed grid, then linearly interpolate
    arbitrary query times. The grid is independent of the query set, so the
    same time has the same mean in training, batching and joint prediction.
    A module RHS registers learnable physical parameters automatically.
    Initial state and integration times are fixed buffers. Interpolation
    is differentiable within each interval, not smooth at grid knots.
    """

    def __init__(
        self,
        rhs: Callable[[Tensor, Tensor], Tensor],
        initial_state: Tensor,
        integration_times: Tensor,
        *,
        component: int = 0,
        time_dim: int = 0,
    ) -> None:
        super().__init__()
        if (
            initial_state.ndim != 1
            or not initial_state.numel()
            or not initial_state.is_floating_point()
            or not torch.isfinite(initial_state).all()
            or integration_times.ndim != 1
            or len(integration_times) < 2
            or integration_times.dtype != initial_state.dtype
            or integration_times.device != initial_state.device
            or not torch.isfinite(integration_times).all()
            or not (integration_times.diff() > 0).all()
        ):
            raise ValueError("Expected finite initial state and increasing integration grid.")
        if type(component) is not int or not 0 <= component < initial_state.numel():
            raise ValueError("Invalid state component.")
        if type(time_dim) is not int or time_dim < 0:
            raise ValueError("Invalid time dimension.")
        self.rhs = rhs
        self.component = component
        self.time_dim = time_dim
        self.register_buffer("initial_state", initial_state.detach().clone())
        self.register_buffer("integration_times", integration_times.detach().clone())

    def forward(self, x: Tensor) -> Tensor:
        grid = self.integration_times
        if (
            x.ndim < 2
            or x.shape[-1] <= self.time_dim
            or x.dtype != grid.dtype
            or x.device != grid.device
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected finite inputs matching the physical trajectory grid.")
        t = x[..., self.time_dim].contiguous()
        if (t < grid[0]).any() or (t > grid[-1]).any():
            raise ValueError("Query time lies outside the integration grid.")
        path = physical_rollout(self.rhs, self.initial_state, grid, max_substeps=len(grid) - 1)
        path = path[:, self.component]
        right = torch.searchsorted(grid, t).clamp(1, len(grid) - 1)
        left = right - 1
        weight = (t - grid[left]) / (grid[right] - grid[left])
        return path[left] + weight * (path[right] - path[left])
