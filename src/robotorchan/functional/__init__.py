"""Functional observations on physical one-dimensional grids."""

from .basis import FunctionalBasis
from .data import FunctionalData, resample_curves
from .kernel import FunctionalKernel

__all__ = ["FunctionalBasis", "FunctionalData", "FunctionalKernel", "resample_curves"]
