"""Restricted symbolic expressions for differentiable physical models.

No Python evaluation, attribute access, imports or arbitrary function calls.
Expressions are parsed once and evaluated using an explicit torch allowlist.
"""

import ast
import keyword
import math
import operator
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from robotorchan.physics.parameters import PhysicalParameter

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_FUNCTIONS = {
    "sin": torch.sin,
    "cos": torch.cos,
    "tanh": torch.tanh,
    "exp": torch.exp,
    "log": torch.log,
    "sqrt": torch.sqrt,
    "abs": torch.abs,
}


class SymbolicPhysicalLaw(nn.Module):
    """Scalar physical law from an explicit expression and ordered input names.

    Parameters are fixed scalar buffers or registered PhysicalParameters.
    Input x has shape (..., n, d); output has shape (..., n).
    Domain errors raise rather than silently clipping the physical law.
    """

    def __init__(
        self,
        expression: str,
        variables: Sequence[str],
        *,
        parameters: Mapping[str, float | PhysicalParameter] | None = None,
    ) -> None:
        super().__init__()
        self.variables = tuple(variables)
        supplied = dict(parameters or {})
        names = (*self.variables, *supplied)
        if (
            not self.variables
            or len(set(names)) != len(names)
            or any(
                not name.isidentifier() or keyword.iskeyword(name) or name in _FUNCTIONS
                for name in names
            )
        ):
            raise ValueError("Require distinct valid variable and parameter names.")
        if len(expression) > 4096:
            raise ValueError("Symbolic expression is too long.")
        try:
            tree = ast.parse(expression, mode="eval")
        except (SyntaxError, RecursionError) as error:
            raise ValueError("Invalid symbolic expression.") from error
        if sum(1 for _ in ast.walk(tree)) > 256:
            raise ValueError("Symbolic expression is too complex.")
        self._validate(tree.body, set(names))
        self.expression = expression
        self._tree = tree.body
        self.parameter_names = tuple(supplied)
        self.coefficients = nn.ModuleList(
            [
                value if isinstance(value, PhysicalParameter) else PhysicalParameter(value)
                for value in supplied.values()
            ]
        )

    @staticmethod
    def _validate(node: ast.AST, names: set[str]) -> None:
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError("Only finite real numeric constants are permitted.")
            try:
                finite = math.isfinite(node.value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError("Only finite real numeric constants are permitted.")
        elif isinstance(node, ast.Name) and node.id in names:
            return
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            SymbolicPhysicalLaw._validate(node.left, names)
            SymbolicPhysicalLaw._validate(node.right, names)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            SymbolicPhysicalLaw._validate(node.operand, names)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
            and len(node.args) == 1
            and not node.keywords
        ):
            SymbolicPhysicalLaw._validate(node.args[0], names)
        else:
            raise ValueError("Unsupported symbolic expression node or unknown name.")

    @staticmethod
    def _evaluate(node: ast.AST, values: dict[str, Tensor], x: Tensor) -> Tensor:
        if isinstance(node, ast.Constant):
            return x.new_tensor(node.value)
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BinOp):
            return _BINARY[type(node.op)](
                SymbolicPhysicalLaw._evaluate(node.left, values, x),
                SymbolicPhysicalLaw._evaluate(node.right, values, x),
            )
        if isinstance(node, ast.UnaryOp):
            value = SymbolicPhysicalLaw._evaluate(node.operand, values, x)
            return -value if isinstance(node.op, ast.USub) else value
        return _FUNCTIONS[node.func.id](SymbolicPhysicalLaw._evaluate(node.args[0], values, x))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2 or x.shape[-1] != len(self.variables) or not x.is_floating_point():
            raise ValueError("Expected floating inputs (..., n, d) matching variables.")
        if not torch.isfinite(x).all():
            raise ValueError("Symbolic inputs must be finite.")
        values = {name: x[..., i] for i, name in enumerate(self.variables)}
        values.update(
            {
                name: parameter().to(x)
                for name, parameter in zip(self.parameter_names, self.coefficients, strict=True)
            }
        )
        result = self._evaluate(self._tree, values, x).expand(x.shape[:-1])
        if not torch.isfinite(result).all():
            raise ValueError("Symbolic expression returned non-finite values.")
        return result
