from dataclasses import replace

import pytest
import torch
from botorch.models import SingleTaskGP
from torch.distributions import Independent, Normal

from robotorchan.functional import FunctionalBasis
from robotorchan.inverse import (
    BoTorchForward,
    InversePosterior,
    InverseProblem,
    LinearObservation,
    fit_inverse_map,
    inverse_identifiability,
)
from robotorchan.physics import calibration_identifiability
from robotorchan.sensitivity import local_sensitivity


def test_whiten_after_measurement_and_mask_with_wide_jacobian():
    theta = torch.zeros(1024, dtype=torch.double)
    y = theta.new_tensor([[0, torch.nan], [torch.nan, 1]])
    covariance = torch.eye(4, dtype=y.dtype)
    covariance[3, 0] = covariance[0, 3] = 0.6
    covariance[0, 1] = covariance[1, 0] = 0.2
    matrix = theta.new_tensor([[2, 1], [-1, 3]])
    calls = 0

    def field(t):
        nonlocal calls
        calls += 1
        return t[..., :4].unflatten(-1, (2, 2))

    problem = InverseProblem(
        parameter_dim=1024,
        observed=y,
        forward=field,
        mask=y.isfinite(),
        observation_operator=LinearObservation(matrix),
    )
    result = inverse_identifiability(problem, theta, covariance=covariance)
    assert calls == 1
    assert result.rank == 2
    assert result.condition_number.isinf()
    rows = result.right_singular_vectors
    assert rows.shape == (2, 1024)
    design = torch.block_diag(matrix, matrix)[[0, 3]]
    retained = covariance[[0, 3]][:, [0, 3]]
    expected = design.mT @ torch.linalg.solve(retained, design)
    scaled = rows[:, :4] * result.singular_values[:, None]
    torch.testing.assert_close(scaled.mT @ scaled, expected)
    assert not rows[:, 4:].count_nonzero()


def test_calibration_default_preserves_full_null_space():
    theta = torch.zeros(5, dtype=torch.double)

    def predict(t):
        return t.sum() * t.new_tensor([1, 2])

    full = calibration_identifiability(predict, theta)
    thin = calibration_identifiability(predict, theta, full_matrices=False)
    assert full.right_singular_vectors.shape == (5, 5)
    assert thin.right_singular_vectors.shape == (2, 5)
    assert full.rank == thin.rank == 1
    torch.testing.assert_close(full.singular_values, thin.singular_values)
    torch.testing.assert_close(
        thin.right_singular_vectors[0].abs(), torch.ones_like(theta) / 5**0.5
    )
    with pytest.raises(TypeError, match="boolean"):
        calibration_identifiability(predict, theta, full_matrices=1)


def test_relative_rank_and_prior_only_direction():
    y = torch.ones(2, dtype=torch.double)
    problem = InverseProblem(
        parameter_dim=2, observed=y, forward=lambda t: t * y.new_tensor([1, 1e-7])
    )
    assert inverse_identifiability(problem, y).rank == 1
    resolved = inverse_identifiability(problem, y, relative_tolerance=1e-9)
    assert resolved.rank == 2
    assert resolved.condition_number.item() == pytest.approx(1e7)
    problem = replace(problem, forward=lambda t: t.sum().expand(2))
    for offset in (-1, 1):
        center = y.new_tensor([offset, -offset])
        target = InversePosterior(
            problem=problem,
            prior=Independent(Normal(center, 1), 1),
            noise=torch.eye(2, dtype=y.dtype),
        )
        estimate = fit_inverse_map(target, center[None]).estimate
        torch.testing.assert_close(estimate, center + 0.4)
        assert inverse_identifiability(problem, estimate).rank == 1


def test_nonzero_local_rank_at_both_equally_probable_modes():
    y = torch.ones(1, dtype=torch.double)
    problem = InverseProblem(parameter_dim=1, observed=y, forward=torch.square)
    target = InversePosterior(
        problem=problem, prior=Independent(Normal(0 * y, 1), 1), noise=y.new_tensor([[0.01]])
    )
    starts = torch.stack((-y, y))
    fit = fit_inverse_map(target, starts)
    torch.testing.assert_close(fit.estimates, starts * 0.995**0.5, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(*fit.losses.unbind())
    assert all(inverse_identifiability(problem, z).rank == 1 for z in fit.estimates)
    assert inverse_identifiability(problem, y * 0).rank == 0


def test_field_coefficients_through_botorch_mean():
    grid = torch.linspace(0, 1, 5, dtype=torch.double)
    basis = FunctionalBasis.piecewise_linear(grid, grid[[0, -1]])
    x = torch.stack((grid, grid.flip(0), grid * 0, grid * 0 + 1))
    model = SingleTaskGP(x, x[:, :1], train_Yvar=x[:, :1] * 0 + 0.01).eval()
    forward = BoTorchForward(model, input_map=lambda z: basis.inverse_transform(z).unsqueeze(-2))
    problem = InverseProblem(parameter_dim=2, observed=grid.new_zeros(1, 1), forward=forward)
    z = grid.new_tensor([0.2, 0.7])
    result = inverse_identifiability(problem, z)
    gradient = local_sensitivity(model, basis.inverse_transform(z), method="finite_difference")
    expected = gradient @ basis.matrix
    assert result.rank == 1
    row = result.right_singular_vectors[0] * result.singular_values[0]
    torch.testing.assert_close(
        torch.outer(row, row), torch.outer(expected, expected), atol=1e-7, rtol=1e-5
    )


def test_invalid_inputs_fail_before_svd():
    y = torch.ones(2, dtype=torch.double)
    problem = InverseProblem(parameter_dim=2, observed=y, forward=torch.square)
    for covariance in (
        y,
        y.float().diag(),
        y.new_zeros(2, 2),
        y.new_tensor([[1, 1], [0, 1]]),
        y.diag() * torch.nan,
    ):
        with pytest.raises(ValueError):
            inverse_identifiability(problem, y, covariance=covariance)
    for point in (y[None], y.float(), y[:1], y * torch.inf):
        with pytest.raises(ValueError):
            inverse_identifiability(problem, point)
    with pytest.raises(ValueError, match="tolerance"):
        inverse_identifiability(problem, y, relative_tolerance=0)
    with pytest.raises(RuntimeError):
        inverse_identifiability(replace(problem, forward=lambda t: t.detach()), y)
    weight = torch.ones_like(y, requires_grad=True)
    with pytest.raises(RuntimeError):
        inverse_identifiability(replace(problem, forward=lambda t: t.detach() * weight), y)
