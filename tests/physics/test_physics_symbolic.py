import pytest
import torch
from gpytorch.kernels import RBFKernel

from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicalParameter, PhysicsMean, SymbolicPhysicalLaw


def test_symbolic_values_gradients_and_state():
    x = torch.tensor([[0.2, 0.5], [0.4, 0.8]], dtype=torch.double, requires_grad=True)
    a = PhysicalParameter(2.0, trainable=True)
    law = SymbolicPhysicalLaw(
        "a * sin(x) + y**2 - 0.5", ["x", "y"], parameters={"a": a}
    ).double()
    expected = 2 * x[:, 0].sin() + x[:, 1].square() - 0.5
    torch.testing.assert_close(law(x), expected)
    grad_x, grad_a = torch.autograd.grad(law(x).sum(), (x, a.raw_value))
    torch.testing.assert_close(grad_x, torch.stack((2 * x[:, 0].cos(), 2 * x[:, 1]), dim=-1))
    torch.testing.assert_close(grad_a, x[:, 0].sin().sum().reshape_as(grad_a))
    copy = SymbolicPhysicalLaw(
        law.expression, law.variables, parameters={"a": PhysicalParameter(1.0, trainable=True)}
    ).double()
    copy.load_state_dict(law.state_dict())
    torch.testing.assert_close(copy(x), expected)
    torch.testing.assert_close(law(x.expand(3, -1, -1)), expected.expand(3, -1))


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "x.__class__",
        "x[0]",
        "open(x)",
        "sin(x, x)",
        "sin(x=x)",
        "unknown + x",
        "[x for x in x]",
        "lambda: x",
        "True",
        "1e999",
    ],
)
def test_symbolic_rejects_unsupported_syntax(expression):
    with pytest.raises(ValueError):
        SymbolicPhysicalLaw(expression, ["x"])


def test_symbolic_constant_and_domain():
    x = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    law = SymbolicPhysicalLaw("2", ["x"])
    torch.testing.assert_close(law(x), x.new_full((2,), 2))
    with pytest.raises(ValueError, match="non-finite"):
        SymbolicPhysicalLaw("log(x)", ["x"])(x)


def test_symbolic_residual_gp():
    x = torch.linspace(0.1, 0.9, 5, dtype=torch.double).unsqueeze(-1)
    law = SymbolicPhysicalLaw("a*x + sin(x)", ["x"], parameters={"a": 2.0})
    y = law(x).unsqueeze(-1)
    model = SingleTaskGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=PhysicsMean(law),
        covar_module=RBFKernel(),
        outcome_transform=None,
    )
    model.eval()
    query = x[:2].clone().requires_grad_()
    posterior = model.posterior(query)
    torch.testing.assert_close(posterior.mean.squeeze(-1), law(query))
    torch.testing.assert_close(
        torch.autograd.grad(posterior.mean.sum(), query)[0], 2 + query.cos()
    )
    assert (posterior.variance > 0).all()
