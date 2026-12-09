"""Fixed affine coordinate mappings between physical and GP model space."""

import torch
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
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


def make_physics_transforms(
    train_X: Tensor, train_Y: Tensor
) -> tuple[AffinePhysicsCoordinates, Normalize, Standardize]:
    """Build matched fixed input bounds and single-output standardization.

    The returned transforms must be passed to the GP with the same raw data.
    Rebuild all three objects when refitting on a different training set.
    Constant input columns, batched data and non-finite data are unsupported.
    """
    if train_X.ndim != 2 or train_Y.shape != (train_X.shape[0], 1):
        raise ValueError("Expected unbatched training inputs (n, d) and outputs (n, 1).")
    if train_X.shape[0] < 2 or train_X.shape[1] == 0:
        raise ValueError("At least two observations and one input dimension are required.")
    if not train_X.is_floating_point() or train_X.dtype != train_Y.dtype:
        raise ValueError("Training inputs and outputs must share a floating point dtype.")
    if train_X.device != train_Y.device:
        raise ValueError("Training inputs and outputs must share a device.")
    if not torch.isfinite(train_X).all() or not torch.isfinite(train_Y).all():
        raise ValueError("Training data must be finite.")
    with torch.no_grad():
        bounds = torch.stack((train_X.amin(dim=0), train_X.amax(dim=0)))
        if (bounds[1] <= bounds[0]).any():
            raise ValueError("Constant input columns require explicit coordinate handling.")
        input_transform = Normalize(d=train_X.shape[-1], bounds=bounds).to(train_X)
        outcome_transform = Standardize(m=1).to(train_Y)
        outcome_transform.train()
        outcome_transform(train_Y)
        coordinates = AffinePhysicsCoordinates(
            input_offset=bounds[0],
            input_scale=bounds[1] - bounds[0],
            output_offset=outcome_transform.means.squeeze(),
            output_scale=outcome_transform.stdvs.squeeze(),
        )
    return coordinates, input_transform, outcome_transform
