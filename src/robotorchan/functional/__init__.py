"""Functional observations on physical one-dimensional grids."""

from .basis import FunctionalBasis
from .data import FunctionalData, resample_curves
from .inputs import make_functional_input_gp, pack_functional_inputs
from .kernel import FunctionalKernel
from .outputs import coordinate_posterior, make_functional_output_gp
from .paired import make_function_to_function_gp

__all__ = [
    "FunctionalBasis",
    "FunctionalData",
    "FunctionalKernel",
    "coordinate_posterior",
    "make_function_to_function_gp",
    "make_functional_input_gp",
    "make_functional_output_gp",
    "pack_functional_inputs",
    "resample_curves",
]
