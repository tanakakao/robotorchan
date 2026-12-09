"""Differentiable dimensionless features from positive physical variables."""

import torch
from torch import Tensor, nn


class DimensionlessFeatures(nn.Module):
    """Compute products of powers of ratios to positive reference scales.

    Each row of exponents defines one feature. The caller supplies reference
    scales in the same units as the inputs; no automatic unit inference occurs.
    """

    def __init__(self, reference: Tensor, exponents: Tensor) -> None:
        super().__init__()
        reference = reference.detach().clone()
        exponents = exponents.detach().clone()
        if reference.ndim != 1 or exponents.ndim != 2:
            raise ValueError("Expected reference (d,) and exponents (k, d).")
        if reference.numel() == 0 or exponents.shape[0] == 0:
            raise ValueError("Reference and exponents must be non-empty.")
        if exponents.shape[-1] != reference.numel():
            raise ValueError("Reference and exponent dimensions differ.")
        if not torch.isfinite(reference).all() or (reference <= 0).any():
            raise ValueError("Reference scales must be finite and positive.")
        if not torch.isfinite(exponents).all():
            raise ValueError("Exponents must be finite.")
        self.register_buffer("reference", reference)
        self.register_buffer("exponents", exponents)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2 or x.shape[-1] != self.reference.numel():
            raise ValueError("Physical feature input dimension does not match.")
        if not x.is_floating_point() or not torch.isfinite(x).all() or (x <= 0).any():
            raise ValueError("Physical features require finite positive floating point inputs.")
        return torch.exp(torch.log(x / self.reference.to(x)) @ self.exponents.to(x).T)
