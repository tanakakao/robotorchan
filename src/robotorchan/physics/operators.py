"""Finite linear observation operators composed from existing differential kernels."""

import torch
from gpytorch.kernels import Kernel
from gpytorch.means import Mean
from torch import Tensor


def linear_operator_inputs(points: Tensor, weights: Tensor) -> Tensor:
    """Pack weighted differential rows (..., n, terms, features) into observations.

    Every row denotes one linear observation, with one observation-noise value.
    Zero-weight padding must still contain valid differential rows.
    """
    if points.ndim < 3 or not points.is_floating_point() or min(points.shape[-3:]) < 1:
        raise ValueError("Expected floating points (..., n, terms, features).")
    if weights.shape != points.shape[:-1]:
        raise ValueError("Weights must match the observation and term dimensions.")
    if weights.dtype != points.dtype or weights.device != points.device:
        raise ValueError("Weights and points must have matching dtype and device.")
    if not torch.isfinite(points).all() or not torch.isfinite(weights).all():
        raise ValueError("Points and weights must be finite.")
    if (weights == 0).all(dim=-1).any():
        raise ValueError("Each operator needs at least one nonzero weight.")
    return torch.cat([points, weights.unsqueeze(-1)], dim=-1).flatten(-2)


def _unpack(x: Tensor, terms: int, feature_dim: int) -> tuple[Tensor, Tensor]:
    if x.shape[-1] != terms * (feature_dim + 1):
        raise ValueError("Input width does not match the configured operator layout.")
    packed = x.unflatten(-1, (terms, feature_dim + 1))
    points, weights = packed[..., :-1], packed[..., -1]
    if not torch.isfinite(packed).all() or (weights == 0).all(dim=-1).any():
        raise ValueError("Operators must have finite entries and nonzero weights.")
    return points, weights


def _validate_layout(terms: int, feature_dim: int) -> None:
    if type(terms) is not int or type(feature_dim) is not int or min(terms, feature_dim) < 1:
        raise ValueError("terms and feature_dim must be positive integers.")


class LinearOperatorKernel(Kernel):
    """Contract a scalar differential covariance with finite observation weights.

    The base kernel receives individual term rows, not the packed operator rows.
    Terms may be located at different spatial points. No new latent GP is created.
    """

    def __init__(self, base_kernel: Kernel, *, terms: int, feature_dim: int) -> None:
        super().__init__()
        _validate_layout(terms, feature_dim)
        self.base_kernel = base_kernel
        self.terms = terms
        self.feature_dim = feature_dim

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if params.get("last_dim_is_batch", False):
            raise ValueError("Linear operators require complete packed rows.")
        p, a = _unpack(x1, self.terms, self.feature_dim)
        q, b = _unpack(x2, self.terms, self.feature_dim)
        result = None
        for i in range(self.terms):
            for j in range(self.terms):
                block = self.base_kernel(p[..., i, :], q[..., j, :], diag=diag, **params)
                if not diag:
                    block = block.to_dense()
                    weight = a[..., i, None] * b[..., None, :, j]
                else:
                    weight = a[..., i] * b[..., j]
                term = block * weight
                result = term if result is None else result + term
        return result


class LinearOperatorMean(Mean):
    """Apply the same finite linear observation operator to a base mean."""

    def __init__(self, base_mean: Mean, *, terms: int, feature_dim: int) -> None:
        super().__init__()
        _validate_layout(terms, feature_dim)
        self.base_mean = base_mean
        self.terms = terms
        self.feature_dim = feature_dim

    def forward(self, x: Tensor) -> Tensor:
        points, weights = _unpack(x, self.terms, self.feature_dim)
        values = self.base_mean(points.flatten(-3, -2))
        return (values.unflatten(-1, (-1, self.terms)) * weights).sum(dim=-1)
