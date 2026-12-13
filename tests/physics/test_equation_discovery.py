import pytest
import torch

from robotorchan.physics import (
    EquationLibrary,
    fit_sparse_equations,
    polynomial_equation_library,
)


def test_polynomial_sparse_equation_recovery():
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(120, 2, generator=generator, dtype=torch.double)
    library = polynomial_equation_library(["x", "y"], degree=3)
    target = 2 * x[:, 0] - 0.5 * x[:, 0] * x[:, 1] + 0.25
    result = fit_sparse_equations(library, x, target, threshold=0.03)
    assert result.converged
    assert result.support.sum() == 3
    expected = torch.zeros(len(library.expressions), 1, dtype=x.dtype)
    for term, coefficient in (("1", 0.25), ("x", 2.0), ("x*y", -0.5)):
        expected[library.expressions.index(term)] = coefficient
    torch.testing.assert_close(result.coefficients, expected)
    query = torch.randn(20, 2, generator=generator, dtype=x.dtype, requires_grad=True)
    law = result.to_law()
    prediction = law(query)
    truth = 2 * query[:, 0] - 0.5 * query[:, 0] * query[:, 1] + 0.25
    torch.testing.assert_close(prediction, truth)
    gradient = torch.autograd.grad(prediction.sum(), query)[0]
    torch.testing.assert_close(
        gradient, torch.stack((2 - 0.5 * query[:, 1], -0.5 * query[:, 0]), dim=-1)
    )


def test_multioutput_scaled_equations_and_zero_column():
    x = torch.linspace(-1, 1, 100, dtype=torch.double).unsqueeze(-1)
    library = EquationLibrary(["x"], ["1", "100*x", "sin(x)", "x*0"])
    target = torch.cat((0.01 * 100 * x, 3 * x.sin()), dim=-1)
    result = fit_sparse_equations(library, x, target, threshold=0.05)
    assert result.support.sum() == 2
    assert not result.support[3].any()
    torch.testing.assert_close(result.to_law(0)(x), target[:, 0])
    torch.testing.assert_close(result.to_law(1)(x), target[:, 1])
    torch.testing.assert_close(result.coefficients[1, 0], x.new_tensor(0.01))


def test_sparse_zero_and_ridge():
    x = torch.linspace(-1, 1, 20, dtype=torch.double).unsqueeze(-1)
    library = EquationLibrary(["x"], ["1", "x", "2*x"])
    result = fit_sparse_equations(library, x, x, ridge=0.1, threshold=0.0)
    assert torch.isfinite(result.coefficients).all()
    zero = fit_sparse_equations(library, x, x, threshold=100)
    assert not zero.support.any()
    torch.testing.assert_close(zero.to_law()(x), torch.zeros_like(x[:, 0]))
    with pytest.raises(ValueError, match="Output index"):
        zero.to_law(1)


def test_equation_discovery_invalid_inputs():
    x = torch.ones(4, 1, dtype=torch.double)
    library = EquationLibrary(["x"], ["x"])
    with pytest.raises(ValueError, match="distinct"):
        EquationLibrary(["x"], ["x", "x"])
    with pytest.raises(ValueError, match="aligned"):
        fit_sparse_equations(library, x, x[:2])
    with pytest.raises(ValueError, match="nonnegative"):
        fit_sparse_equations(library, x, x, ridge=-1)
    with pytest.raises(ValueError, match="512"):
        polynomial_equation_library(["x", "y", "z"], degree=20)
