"""Physical state-transition and derivative means in decision-aligned coordinates."""

from collections.abc import Callable

import torch
from torch import Tensor, nn


class PhysicalTransition(nn.Module):
    """Scalar component of an explicit RK4 physical transition or rate.

    Rows contain [state, time, duration, known covariates] in that order.
    The RHS receives batched time (..., n), state (..., n, d), and
    covariates (..., n, c). Covariates are held constant over each interval.
    For rate prediction, duration is omitted from the rows. The same layout
    works with lag-zero autoregressive forecasts and decision features.
    """

    def __init__(
        self,
        rhs: Callable[[Tensor, Tensor, Tensor], Tensor],
        *,
        state_dim: int,
        component: int = 0,
        substeps: int = 1,
        rate_only: bool = False,
    ) -> None:
        super().__init__()
        if type(state_dim) is not int or state_dim < 1:
            raise ValueError("Expected positive state dimension.")
        if type(component) is not int or not 0 <= component < state_dim:
            raise ValueError("Invalid state component.")
        if type(substeps) is not int or substeps < 1:
            raise ValueError("Expected positive substep count.")
        self.rhs = rhs
        self.state_dim = state_dim
        self.component = component
        self.substeps = substeps
        self.rate_only = rate_only

    def forward(self, x: Tensor) -> Tensor:
        d = self.state_dim
        width = d + (1 if self.rate_only else 2)
        if (
            x.ndim < 2
            or x.shape[-1] < width
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Expected finite state, time and decision features.")
        state, time = x[..., :d], x[..., d]
        controls = x[..., width:]

        def rate(t: Tensor, s: Tensor) -> Tensor:
            value = self.rhs(t, s, controls)
            if (
                not isinstance(value, Tensor)
                or value.shape != s.shape
                or value.dtype != s.dtype
                or value.device != s.device
                or not torch.isfinite(value).all()
            ):
                raise ValueError("RHS must return finite rates matching the state.")
            return value

        if self.rate_only:
            return rate(time, state)[..., self.component]
        duration = x[..., d + 1]
        if (duration <= 0).any():
            raise ValueError("Transition duration must be positive.")
        h = duration / self.substeps
        step = h.unsqueeze(-1)
        for i in range(self.substeps):
            t = time + i * h
            k1 = rate(t, state)
            k2 = rate(t + h / 2, state + step * k1 / 2)
            k3 = rate(t + h / 2, state + step * k2 / 2)
            k4 = rate(t + h, state + step * k3)
            state = state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            if not torch.isfinite(state).all():
                raise ValueError("Nonfinite physical transition.")
        return state[..., self.component]
