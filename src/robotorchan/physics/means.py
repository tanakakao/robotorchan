"""Physical mean functions compatible with standard GPyTorch GP models."""

from collections.abc import Callable

import torch
from gpytorch.means import Mean
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates


class PhysicsMean(Mean):
    """Evaluate a differentiable scalar physical model in GP coordinates.

    The physical callable accepts (..., n, d) and returns (..., n).
    Use a torch module to register learnable parameters and fixed buffers.
    An ordinary callable must not capture unregistered trainable tensors.
    """

    def __init__(
        self,
        physical_model: Callable[[Tensor], Tensor],
        *,
        coordinates: AffinePhysicsCoordinates | None = None,
    ) -> None:
        super().__init__()
        self.physical_model = physical_model
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def forward(self, x: Tensor) -> Tensor:
        physical_x = self.coordinates.to_physical_inputs(x)
        y = self.physical_model(physical_x)
        if not isinstance(y, Tensor) or y.shape != x.shape[:-1]:
            raise ValueError("Physical mean must return a tensor of shape (..., n).")
        if y.dtype != x.dtype or y.device != x.device:
            raise ValueError("Physical mean must preserve input dtype and device.")
        if not torch.isfinite(y).all():
            raise ValueError("Physical mean returned a non-finite value.")
        return self.coordinates.to_model_outputs(y)
