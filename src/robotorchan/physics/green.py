"""Finite quadrature covariance induced by a physical Green function."""

from collections.abc import Callable

import torch
from gpytorch.kernels import Kernel
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates


class GreenFunctionKernel(Kernel):
    """Covariance of a linear response to a discretized Gaussian forcing.

    The response callback G(u, nodes) returns (..., n, m). The forcing
    kernel acts on m fixed quadrature nodes. Weights approximate integration
    against a correlated forcing field, not continuous white noise.
    """

    def __init__(
        self,
        forcing_kernel: Kernel,
        response: Callable[[Tensor, Tensor], Tensor],
        nodes: Tensor,
        weights: Tensor,
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__(batch_shape=forcing_kernel.batch_shape)
        if nodes.ndim != 2 or min(nodes.shape) == 0 or weights.shape != nodes.shape[:1]:
            raise ValueError("Expected nodes (m, d) and weights (m,).")
        if (
            not nodes.is_floating_point()
            or nodes.dtype != weights.dtype
            or nodes.device != weights.device
            or not torch.isfinite(nodes).all()
            or not torch.isfinite(weights).all()
        ):
            raise ValueError("Nodes and weights must be finite matching floating tensors.")
        self.register_buffer("nodes", nodes.detach().clone())
        self.register_buffer("weights", weights.detach().clone())
        self.forcing_kernel = forcing_kernel
        self.response = response
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def _response(self, x: Tensor) -> Tensor:
        u = self.coordinates.to_physical_inputs(x)
        value = self.response(u, self.nodes.to(u))
        if not isinstance(value, Tensor) or value.shape != (*u.shape[:-1], len(self.nodes)):
            raise ValueError("Response must have shape (..., n, m).")
        if value.dtype != u.dtype or value.device != u.device or not torch.isfinite(value).all():
            raise ValueError("Response must be finite and preserve dtype and device.")
        return value * self.weights.to(u) / self.coordinates.output_scale.to(u)

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Green responses require full input coordinates.")
        a, b = self._response(x1), self._response(x2)
        nodes = self.nodes.to(x1)
        cov = self.forcing_kernel(nodes, nodes, **params).to_dense()
        projected = a @ cov
        if diag:
            return (projected * b).sum(dim=-1)
        return projected @ b.transpose(-1, -2)


def dirichlet_poisson_green_1d(x: Tensor, nodes: Tensor) -> Tensor:
    """Green function of -d²/dx² on [0, 1] with zero endpoint values."""
    if x.shape[-1] != 1 or nodes.shape[-1] != 1:
        raise ValueError("The interval Green function requires one-dimensional coordinates.")
    if ((x < 0) | (x > 1)).any() or ((nodes < 0) | (nodes > 1)).any():
        raise ValueError("The interval Green function requires coordinates in [0, 1].")
    u, v = x[..., 0].unsqueeze(-1), nodes[:, 0]
    return torch.minimum(u, v) * (1 - torch.maximum(u, v))
