"""Selected value and first-derivative observations from native GPyTorch kernels."""

from typing import Literal

import torch
from gpytorch.kernels import Kernel, Matern52KernelGrad, RBFKernelGrad
from gpytorch.means import Mean
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates


_EMPTY_BATCH_SHAPE = torch.Size()


def derivative_inputs(x: Tensor, kind: int | Tensor = 0) -> Tensor:
    """Append an observation index: zero for value, j+1 for partial j.

    A tensor of indices must match all point and batch axes of x.
    Missing observations are represented by omitting rows, not NaN targets.
    """
    if x.ndim < 2 or not x.is_floating_point() or x.shape[-1] == 0:
        raise ValueError("Expected floating spatial inputs (..., n, d).")
    index = torch.as_tensor(kind, device=x.device)
    if index.ndim == 0:
        index = index.expand(x.shape[:-1])
    if index.shape != x.shape[:-1]:
        raise ValueError("Observation indices must match input point and batch axes.")
    index = index.to(x)
    if (
        not torch.isfinite(index).all()
        or (index != index.round()).any()
        or (index < 0).any()
        or (index > x.shape[-1]).any()
    ):
        raise ValueError("Observation index must be an integer from zero to input dimension.")
    return torch.cat([x, index.unsqueeze(-1)], dim=-1)


class DerivativeObservationKernel(Kernel):
    """Select rows and columns of a native value/gradient covariance.

    The underlying kernel operates in model spatial coordinates. Targets
    represent the model-space latent response or its derivative with respect
    to physical coordinates. All targets are divided by the same output scale;
    the derivative chain rule additionally divides by the input scale.
    Use no generic outcome transform on the heterogeneous observation rows.
    """

    def __init__(
        self,
        spatial_dim: int,
        *,
        kind: Literal["rbf", "matern52"] = "rbf",
        coordinates: AffinePhysicsCoordinates | None = None,
        batch_shape: torch.Size = _EMPTY_BATCH_SHAPE,
    ) -> None:
        super().__init__(batch_shape=batch_shape)
        if type(spatial_dim) is not int or spatial_dim < 1:
            raise ValueError("spatial_dim must be a positive integer.")
        if kind == "rbf":
            cls = RBFKernelGrad
        elif kind == "matern52":
            cls = Matern52KernelGrad
        else:
            raise ValueError("Unknown derivative kernel kind.")
        self.spatial_dim = spatial_dim
        self.base_kernel = cls(ard_num_dims=spatial_dim, batch_shape=batch_shape)
        self.coordinates = coordinates if coordinates is not None else AffinePhysicsCoordinates()

    def _split(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if x.shape[-1] != self.spatial_dim + 1:
            raise ValueError("Expected spatial coordinates and an observation index.")
        spatial = x[..., :-1]
        checked = derivative_inputs(spatial, x[..., -1])
        ids = checked[..., -1].long()
        scale = self.coordinates.input_scale.to(x)
        if scale.ndim and scale.numel() != self.spatial_dim:
            raise ValueError("Input scale dimension does not match.")
        weights = torch.cat([x.new_ones(1), scale.expand(self.spatial_dim).reciprocal()])
        return spatial, ids, weights[ids]

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Derivative observations require the full spatial input.")
        u, i, a = self._split(x1)
        v, j, b = self._split(x2)
        stride = self.spatial_dim + 1
        i = i + stride * torch.arange(u.shape[-2], device=u.device)
        j = j + stride * torch.arange(v.shape[-2], device=v.device)
        # Native kernels interleave value and derivatives for each input point.
        # Evaluate the full cross covariance even for diag: observation kinds
        # can differ between paired rows, unlike the native self diagonal.
        full = self.base_kernel(u, v, **params).to_dense()
        batch = torch.broadcast_shapes(full.shape[:-2], i.shape[:-1], j.shape[:-1])
        full = full.expand(*batch, *full.shape[-2:])
        rows = i.expand(*batch, i.shape[-1]).unsqueeze(-1).expand(*batch, -1, full.shape[-1])
        selected = full.gather(-2, rows)
        cols = j.expand(*batch, j.shape[-1]).unsqueeze(-2).expand(*batch, i.shape[-1], -1)
        selected = selected.gather(-1, cols)
        selected = selected * a.unsqueeze(-1) * b.unsqueeze(-2)
        if diag:
            return selected.diagonal(dim1=-2, dim2=-1)
        return selected


class DerivativeConstantMean(Mean):
    """Trainable constant for value observations; zero for partial derivatives."""

    def __init__(self) -> None:
        super().__init__()
        self.register_parameter("constant", torch.nn.Parameter(torch.zeros(())))

    def forward(self, x: Tensor) -> Tensor:
        return torch.where(x[..., -1] == 0, self.constant.to(x), x.new_zeros(()))


def derivative_targets(
    y: Tensor,
    kind: Tensor,
    coordinates: AffinePhysicsCoordinates,
    variance: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Standardize physical observations and their known noise variances.

    Values use (y-offset)/scale; physical derivatives use y/scale.
    Inputs to the kernel must already be in model spatial coordinates.
    """
    if y.ndim < 2 or y.shape[-1] != 1 or kind.shape != y.shape[:-1]:
        raise ValueError("Expected targets (..., n, 1) and observation indices (..., n).")
    if not y.is_floating_point() or not torch.isfinite(y).all():
        raise ValueError("Targets must be finite floating tensors.")
    kind = kind.to(y)
    if not torch.isfinite(kind).all() or (kind != kind.round()).any() or (kind < 0).any():
        raise ValueError("Observation indices must be nonnegative integers.")
    offset = torch.where(kind.unsqueeze(-1) == 0, coordinates.output_offset.to(y), 0.0)
    scale = coordinates.output_scale.to(y)
    transformed = (y - offset) / scale
    if variance is None:
        return transformed, None
    if (
        variance.shape != y.shape
        or variance.dtype != y.dtype
        or variance.device != y.device
        or not torch.isfinite(variance).all()
        or (variance <= 0).any()
    ):
        raise ValueError("Known variances must be positive finite matching tensors.")
    return transformed, variance / scale.square()
