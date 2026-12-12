"""Exact finite equalities, truncated draws and variational probit objectives."""

import math

import pytest
import torch

from robotorchan.physics import (
    condition_gaussian_equalities,
    probit_expected_log_likelihood,
    repair_gaussian_covariance,
    sample_truncated_gaussian,
)


def test_exact_linear_equality_moments():
    mean = torch.tensor([1.0, 2.0, 3.0], dtype=torch.double)
    covariance = torch.eye(3, dtype=mean.dtype)
    matrix = mean.new_tensor([[1.0, 1.0, 1.0]])
    target = mean.new_tensor([0.0])
    updated, remaining = condition_gaussian_equalities(mean, covariance, matrix, target)
    torch.testing.assert_close(matrix @ updated, target)
    torch.testing.assert_close(matrix @ remaining, torch.zeros_like(matrix), atol=1e-12, rtol=0)
    torch.testing.assert_close(updated, mean - 2)
    assert torch.linalg.eigvalsh(remaining).min() >= -1e-12
    with pytest.raises(ValueError, match="positive definite"):
        condition_gaussian_equalities(mean, covariance, matrix * 0, target)


def test_truncated_gaussian_draws_and_moments():
    mean = torch.zeros(2, dtype=torch.double)
    covariance = mean.new_tensor([[1.0, 0.5], [0.5, 1.0]])
    matrix = mean.new_tensor([[1.0, 0.0]])
    lower = mean.new_zeros(1)
    rng = torch.Generator().manual_seed(42)
    draws = sample_truncated_gaussian(
        mean, covariance, matrix, lower, num_samples=8000, generator=rng
    )
    assert draws.shape == (8000, 2)
    assert (draws @ matrix.T >= lower).all()
    expected = covariance[:, 0] * math.sqrt(2 / math.pi)
    torch.testing.assert_close(draws.mean(0), expected, atol=0.035, rtol=0)
    expected_cov = covariance - torch.outer(covariance[:, 0], covariance[:, 0]) * (2 / math.pi)
    torch.testing.assert_close(torch.cov(draws.T), expected_cov, atol=0.05, rtol=0)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        sample_truncated_gaussian(
            mean, covariance, matrix, lower + 100, num_samples=4, max_draws=16
        )


def test_variational_probit_objective_gradients():
    mean = torch.tensor([-0.5, 0.5], dtype=torch.double, requires_grad=True)
    variance = torch.full_like(mean, 0.3, requires_grad=True)
    rng = torch.Generator().manual_seed(9)
    samples = torch.randn(4096, 2, dtype=mean.dtype, generator=rng)
    lower = torch.zeros_like(mean)
    objective = probit_expected_log_likelihood(mean, variance, lower, softness=0.2, samples=samples)
    assert (objective <= 0).all()
    assert objective[1] > objective[0]
    objective.sum().backward()
    assert (mean.grad > 0).all()
    assert torch.isfinite(variance.grad).all()
    with pytest.raises(ValueError, match="positive"):
        probit_expected_log_likelihood(mean, variance, lower, softness=0, samples=samples)


def test_bounded_covariance_repair_before_exact_conditioning():
    mean = torch.zeros(3, dtype=torch.double)
    covariance = torch.diag(mean.new_tensor([1.0, 0.5, -1e-10]))
    repaired = repair_gaussian_covariance(covariance, atol=1e-9)
    torch.testing.assert_close(repaired, torch.diag(mean.new_tensor([1.0, 0.5, 0.0])))
    assert torch.linalg.matrix_norm(repaired - covariance, ord=2) <= 1e-9
    matrix = mean.new_tensor([[1.0, 1.0, 0.0]])
    target = mean.new_tensor([1.0])
    updated, remaining = condition_gaussian_equalities(mean, repaired, matrix, target)
    torch.testing.assert_close(matrix @ updated, target)
    torch.testing.assert_close(matrix @ remaining, torch.zeros_like(matrix), atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="indefinite beyond tolerance"):
        repair_gaussian_covariance(covariance, atol=1e-12)
    skewed = covariance.clone()
    skewed[0, 1] = 0.1
    with pytest.raises(ValueError, match="asymmetry"):
        repair_gaussian_covariance(skewed, atol=1e-9)
