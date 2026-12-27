"""Functional observations on physical one-dimensional grids."""

from .basis import FunctionalBasis
from .data import FunctionalData, resample_curves
from .inputs import make_functional_input_gp, pack_functional_inputs
from .kernel import FunctionalKernel

__all__ = [
    "FunctionalBasis",
    "FunctionalData",
    "FunctionalKernel",
    "make_functional_input_gp",
    "pack_functional_inputs",
    "resample_curves",
]
