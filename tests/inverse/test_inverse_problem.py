from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from robotorchan.inverse import InverseEvaluation, InverseProblem
from robotorchan.physics import (
    calibration_laplace,
    fit_calibration_map,
    gaussian_calibration_log_likelihood,
)


@pytest.fixture
def problem():
    return InverseProblem(
        parameter_dim=2,
        observed=torch.tensor([1.0, 2.0]),
        forward=Mock(side_effect=lambda x: x),
        bounds=torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_masked_batch_and_gradient(dtype):
    y = torch.tensor([[1.0, float("nan")], [3.0, 4.0]], dtype=dtype)
    p = InverseProblem(
        parameter_dim=2,
        forward=lambda t: t.square(),
        observation_operator=lambda z: torch.stack((z, 2 * z), dim=-2),
        observed=y,
        mask=y.isfinite(),
    )
    theta = torch.arange(12, dtype=dtype).reshape(2, 3, 2).requires_grad_()
    result = p.evaluate(theta)
    assert isinstance(result, InverseEvaluation)
    assert result.theta is theta
    assert result.indices.tolist() == [0, 2, 3]
    assert result.observed.tolist() == [1.0, 3.0, 4.0]
    assert result.predicted.shape == (2, 3, 3)
    torch.testing.assert_close(result.residual[0, 1], y.new_tensor([-3.0, -5.0, -14.0]))
    grad = torch.autograd.grad(result.residual.sum(), theta)[0]
    torch.testing.assert_close(grad, theta * y.new_tensor([-6.0, -4.0]))


def test_masked_calibration_matches_scalar_conditioning():
    # Retained sensitivities [1, 2], correlated measurement errors and N(0,1) prior.
    y = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.double)
    covariance = y.new_tensor([[1.0, 0.0, 0.5], [0.0, 2.0, 0.0], [0.5, 0.0, 1.0]])
    p = InverseProblem(
        parameter_dim=1,
        observed=y,
        mask=y.isfinite(),
        forward=lambda t: t * y.new_tensor([1.0, -1.0, 2.0]),
    )

    def target(t):
        result = p.evaluate(t)
        noise = covariance[result.indices][:, result.indices]
        return (
            gaussian_calibration_log_likelihood(result.observed, result.predicted, noise)
            - t.square().sum() / 2
        )

    fit = fit_calibration_map(target, y.new_zeros(1))
    posterior = calibration_laplace(target, fit.mode)
    # R^{-1} A = [0, 2], so posterior precision = 5 and natural parameter = 6.
    torch.testing.assert_close(fit.mode, y.new_tensor([1.2]), rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(posterior.variance, y.new_tensor([0.2]), rtol=1e-6, atol=1e-8)


def test_inclusive_bounds_and_one_vectorized_call(problem):
    theta = problem.bounds.clone()
    result = problem.evaluate(theta)
    problem.forward.assert_called_once_with(theta)
    torch.testing.assert_close(result.predicted, theta)
    assert result.indices.tolist() == [0, 1]


@pytest.mark.parametrize(
    "changes",
    [
        {"parameter_dim": True},
        {"parameter_dim": 0},
        {"parameter_dim": 3},
        {"observed": torch.tensor(1.0)},
        {"observed": torch.empty(0)},
        {"observed": torch.ones(2, dtype=torch.long)},
        {"observed": torch.tensor([float("nan")])},
        {"mask": torch.zeros(2, dtype=torch.bool)},
        {"mask": torch.ones(2)},
        {"mask": torch.ones(1, dtype=torch.bool)},
        {"mask": torch.ones(2, dtype=torch.bool, device="meta")},
        {"observed": torch.tensor([float("inf"), 1.0]), "mask": torch.tensor([False, True])},
        {"bounds": torch.ones(2, 2)},
        {"bounds": torch.ones(3, 2)},
        {"bounds": torch.ones(2, 2, dtype=torch.double)},
        {"bounds": torch.full((2, 2), float("inf"))},
        {"bounds": torch.ones(2, 2, device="meta")},
        {"forward": None},
        {"observation_operator": 1},
    ],
)
def test_invalid_contract(problem, changes):
    with pytest.raises((ValueError, TypeError)):
        replace(problem, **changes)


@pytest.mark.parametrize(
    "theta",
    [
        torch.tensor(1.0),
        torch.ones(3),
        torch.empty(0, 2),
        torch.ones(2, dtype=torch.double),
        torch.ones(2, device="meta"),
        torch.tensor([float("nan"), 0.0]),
        torch.tensor([[0.0, 0.0], [1.1, 0.0]]),
        torch.tensor([0.0, -0.1]),
    ],
)
def test_invalid_input_prevents_simulation(problem, theta):
    with pytest.raises(ValueError, match="theta"):
        problem.evaluate(theta)
    problem.forward.assert_not_called()


@pytest.mark.parametrize("name", ["forward", "observation_operator"])
@pytest.mark.parametrize(
    "output",
    [
        None,
        torch.zeros(2),
        torch.ones(3, 1),
        torch.ones(3, 2, dtype=torch.double),
        torch.ones(3, 2, device="meta"),
        torch.tensor([[1.0, float("nan")]]).expand(3, 2),
    ],
)
def test_failed_output_even_at_masked_coordinate(problem, name, output):
    p = replace(problem, mask=torch.tensor([True, False]), **{name: lambda x: output})
    with pytest.raises((ValueError, TypeError)):
        p.evaluate(torch.ones(3, 2))


def test_callback_exception_propagates(problem):
    problem.forward.side_effect = RuntimeError("solver failed")
    with pytest.raises(RuntimeError, match="solver failed"):
        problem.evaluate(torch.ones(2))
