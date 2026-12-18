"""Import explicit equation data without executing an external search backend."""

from collections.abc import Sequence

import torch
from torch import Tensor

from robotorchan.physics.equation_learning.discovery import EquationLibrary
from robotorchan.physics.parameters import PhysicalParameter
from robotorchan.physics.symbolic import SymbolicPhysicalLaw


def import_symbolic_expression(expression: str, variables: Sequence[str]) -> SymbolicPhysicalLaw:
    """Import a Python-style scalar expression exported by an external tool.

    Only the existing restricted symbolic grammar is accepted. The caller
    must explicitly translate unsupported operators, constants and symbols.
    No sympify, eval, arbitrary object conversion or backend import is used.
    """
    if not isinstance(expression, str):
        raise TypeError("Expected an explicit expression string.")
    return SymbolicPhysicalLaw(expression, variables)


def import_equation_coefficients(
    library: EquationLibrary,
    coefficients: Tensor,
    *,
    output: int = 0,
    trainable: bool = False,
) -> SymbolicPhysicalLaw:
    """Import one output from an external (outputs, terms) coefficient table.

    For example, PySINDy coefficients() has this orientation. The caller
    supplies candidate expressions in exactly the external feature order.
    No automatic translation of backend-specific feature labels is attempted.
    Exact zeros are omitted; no threshold or rounding is imposed.
    """
    if (
        coefficients.ndim != 2
        or coefficients.shape[1] != len(library.expressions)
        or not coefficients.is_floating_point()
        or not torch.isfinite(coefficients).all()
    ):
        raise ValueError("Expected finite floating coefficients (outputs, terms).")
    if type(output) is not int or not 0 <= output < coefficients.shape[0]:
        raise ValueError("Output index is outside coefficient table.")
    terms = []
    parameters = {}
    for j, expression in enumerate(library.expressions):
        value = coefficients[output, j]
        if value == 0:
            continue
        name = f"coef_{j}"
        while name in library.variables:
            name += "_"
        terms.append(f"{name}*({expression})")
        parameters[name] = PhysicalParameter(value.detach().clone(), trainable=trainable)
    law = SymbolicPhysicalLaw(
        "+".join(terms) if terms else "0", library.variables, parameters=parameters
    )
    return law.to(coefficients)
