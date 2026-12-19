"""Analytic and native GP derivative sensitivity checks."""

import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from torch.distributions import Normal

from robotorchan.sensitivity import dgsm, local_sensitivity


@pytest.mark.parametrize("method", ["autograd", "finite_difference"])
def test_local_quadratic(method):
    x = torch.tensor([[1.0, 2.0], [-3.0, 4.0]], dtype=torch.double)
    expected = torch.stack([2 * x[:, 0], torch.full_like(x[:, 1], 3)], dim=-1)

    def response(z):
        return z[:, 0].square() + 3 * z[:, 1]

    result = local_sensitivity(response, x, method=method, batch_size=1)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(
        local_sensitivity(response, x[0], dims=[1, 0], method=method), expected[0].flip(0)
    )


def test_dgsm_normal_analytic():
    law = [Normal(torch.tensor(2.0, dtype=torch.double), 1.0), Normal(0.0, 1.0)]
    law[1] = Normal(torch.tensor(0.0, dtype=torch.double), 1.0)
    result = dgsm(
        lambda x: x[:, 0].square() + 3 * x[:, 1],
        law,
        n_samples=8192,
        seed=19,
    )
    torch.testing.assert_close(
        result.indices, torch.tensor([20.0, 9.0], dtype=torch.double), rtol=0.02, atol=0
    )
    assert result.dims == (0, 1)
    assert result.gradients.shape == (8192, 2)


def test_dgsm_explicit_samples_and_output_selection():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.double)
    result = dgsm(lambda z: torch.stack([z[:, 0], 4 * z[:, 1]], -1), x, output_index=1)
    torch.testing.assert_close(result.indices, x.new_tensor([0.0, 16.0]))
    assert result.inputs is x


def test_gp_derivative_in_raw_coordinates():
    x = torch.linspace(10, 20, 9, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(x, (x / 5).sin(), input_transform=Normalize(d=1))
    model.eval()
    points = x[1:-1]
    analytic = local_sensitivity(model, points, batch_size=3)
    numerical = local_sensitivity(model, points, method="finite_difference", step=1e-4)
    torch.testing.assert_close(analytic, numerical, atol=1e-6, rtol=1e-4)
    assert not points.requires_grad
    assert all(p.grad is None for p in model.parameters())


def test_invalid_sensitivity_options():
    x = torch.ones(3, 2)
    with pytest.raises(ValueError, match="unique"):
        local_sensitivity(lambda z: z.sum(-1), x, dims=[0, 0])
    with pytest.raises(ValueError, match="coordinate"):
        local_sensitivity(lambda z: z.sum(-1), x, dims=[2])
    with pytest.raises(ValueError, match="step"):
        local_sensitivity(lambda z: z.sum(-1), x, method="finite_difference", step=0)
    with pytest.raises(ValueError, match="no gradient"):
        local_sensitivity(lambda z: z.detach().sum(-1), x)
    with pytest.raises(ValueError, match="DGSM"):
        dgsm(lambda z: z.sum(-1), x[:1])
    with pytest.raises(ValueError, match="output_index"):
        local_sensitivity(lambda z: z, x)
