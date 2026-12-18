import pytest
import torch

from robotorchan.physics import (
    EquationLibrary,
    import_equation_coefficients,
    import_symbolic_expression,
)


def test_import_expression():
    x = torch.tensor([[0.2], [0.6]], dtype=torch.double, requires_grad=True)
    law = import_symbolic_expression("2*sin(x) + x**2/3", ["x"])
    torch.testing.assert_close(law(x), 2 * x[:, 0].sin() + x[:, 0].square() / 3)
    gradient = torch.autograd.grad(law(x).sum(), x)[0]
    torch.testing.assert_close(gradient, 2 * x.cos() + 2 * x / 3)
    with pytest.raises(ValueError):
        import_symbolic_expression("x.__class__", ["x"])
    with pytest.raises(ValueError):
        import_symbolic_expression("Piecewise((x, x > 0), (0, True))", ["x"])


def test_import_external_coefficients():
    x = torch.tensor([[0.2, 0.6], [0.7, 0.3]], dtype=torch.double)
    library = EquationLibrary(["x", "v"], ["1", "x", "v", "x*v"])
    coefficients = x.new_tensor([[0, 0, 1, 0], [0, -1, 0, 0]])
    for output in range(2):
        law = import_equation_coefficients(library, coefficients, output=output, trainable=True)
        torch.testing.assert_close(law(x), (library(x) @ coefficients.mT)[:, output])
        assert len(law.coefficients) == 1
        assert law.coefficients[0].raw_value.requires_grad
    with pytest.raises(ValueError, match="coefficients"):
        import_equation_coefficients(library, coefficients.mT)
    with pytest.raises(ValueError, match="Output index"):
        import_equation_coefficients(library, coefficients, output=2)
    zero = import_equation_coefficients(library, torch.zeros_like(coefficients))
    torch.testing.assert_close(zero(x), x.new_zeros(len(x)))
