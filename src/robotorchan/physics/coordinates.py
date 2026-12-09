"""Fixed affine coordinate mappings between physical and GP model space."""

import torch
from torch import Tensor, nn


def _constant(value: float | Tensor) -> Tensor:
    result = torch.as_tensor(value).detach().clone()
    if not result.is_floating_point():
        result = result.to(torch.get_default_dtype())
    if not torch.isfinite(result).all():
        raise ValueError("Coordinate constants must be finite.")
    return result


class AffinePhysicsCoordinates(nn.Module):
    """Map model inputs to physical units and physical outputs to model units.

    Offsets and scales are fixed buffers. Input constants are scalars or vectors;
    output constants are scalar because this contract is single-output.
    """

    def __init__(
        self,
        *,
        input_offset: float | Tensor = 0.0,
        input_scale: float | Tensor = 1.0,
        output_offset: float | Tensor = 0.0,
        output_scale: float | Tensor = 1.0,
    ) -> None:
        super().__init__()
        a, b = _constant(input_offset), _constant(input_scale)
        m, s = _constant(output_offset), _constant(output_scale)
        if a.ndim > 1 or b.ndim > 1 or m.ndim != 0 or s.ndim != 0:
            raise ValueError("Use scalar/vector input and scalar output constants.")
        if a.ndim == b.ndim == 1 and a.shape != b.shape:
            raise ValueError("Input offset and scale vectors must have equal lengths.")
        if (b <= 0).any() or s <= 0:
            raise ValueError("Coordinate scales must be strictly positive.")
        self.register_buffer("input_offset", a)
        self.register_buffer("input_scale", b)
        self.register_buffer("output_offset", m)
        self.register_buffer("output_scale", s)

    def to_physical_inputs(self, x: Tensor) -> Tensor:
        """Invert the fixed input normalization."""
        if x.ndim < 2 or not x.is_floating_point():
            raise ValueError("Expected floating point inputs with shape (..., n, d).")
        for constant in (self.input_offset, self.input_scale):
            if constant.ndim and constant.numel() != x.shape[-1]:
                raise ValueError("Input coordinate dimension does not match.")
        return x * self.input_scale.to(x) + self.input_offset.to(x)

    def to_model_outputs(self, y: Tensor) -> Tensor:
        """Apply the fixed scalar output standardization."""
        return (y - self.output_offset.to(y)) / self.output_scale.to(y)
