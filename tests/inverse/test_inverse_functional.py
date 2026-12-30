"""Joint inverse likelihoods for curves, checked against scalar GP rows."""

from dataclasses import replace

import pytest
import torch
from torch.distributions import Independent, MultivariateNormal, Normal

from robotorchan.functional import (
    FunctionalData,
    curve_integral_moments,
    make_functional_output_gp,
)
from robotorchan.inverse import (
    BoTorchForward,
    InverseProblem,
    LinearObservation,
    evaluate_surrogate,
    make_functional_inverse_posterior,
    make_inverse_variance_reduction,
)
from robotorchan.physics.integral import trapezoid_weights


@pytest.fixture
def curves():
    x = torch.tensor([[0.0], [0.6], [1.0]], dtype=torch.double)
    a = x.new_tensor([0, 0.2, 0.8, 1])
    b = x.new_tensor([0.1, 0.55, 0.9])
    model = make_functional_output_gp(
        x, [FunctionalData(a, x[:2] + a.square()), FunctionalData(b, x[2:] + b.square())]
    )
    grid = x.new_tensor([-0.1, 0.13, 0.24, 0.5, 0.72])
    y = x.new_tensor([[torch.nan, 0.3, 0.4, torch.nan, 0.9]])
    data = FunctionalData(grid, y, y.isfinite())
    prior = Independent(Normal(x.new_zeros(1), 1.0), 1)
    return model, data, prior


def test_retained_sensor_likelihood_and_gradients(curves):
    model, data, prior = curves
    grid = data.grid
    r = torch.diag(grid.square() + 0.01) + 0.03
    target = make_functional_inverse_posterior(model, data, prior, noise_covariance=r)
    theta = grid.new_tensor([0.21, 0.34, 0.75, 0.88]).reshape(2, 2, 1).requires_grad_()
    result, cov = evaluate_surrogate(target.problem, theta)
    # Missing first node lies outside training support and must never be queried.
    h = torch.eye(5, dtype=grid.dtype)[[1, 2, 4]]
    nodes = h @ grid
    rows = torch.stack(torch.broadcast_tensors(theta, nodes), -1)
    native = model.posterior(rows, observation_noise=False)
    mean = native.mean.squeeze(-1)
    k = native.distribution.covariance_matrix
    y = grid.new_tensor([0.3, 0.4, 0.9])
    torch.testing.assert_close(result.observed, y)
    torch.testing.assert_close(result.predicted, mean)
    torch.testing.assert_close(cov, k)
    expected = MultivariateNormal(mean, k + h @ r @ h.T).log_prob(y)
    actual = target.log_likelihood(theta)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(target.log_likelihood(theta[0, 0]), expected[0, 0])
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), theta)[0], torch.autograd.grad(expected.sum(), theta)[0]
    )
    diagonal = Normal(mean, (k + h @ r @ h.T).diagonal(dim1=-2, dim2=-1).sqrt())
    assert (actual - diagonal.log_prob(y).sum(-1)).abs().max() > 1e-3
    with pytest.raises(MemoryError):
        replace(target, max_covariance_bytes=4 * 3 * 3 * 8 - 1).log_likelihood(theta)
    with pytest.raises(ValueError, match="scalar GP"):
        make_inverse_variance_reduction(target, theta[0], simulator_variance=0.1)


def test_single_sensor_and_explicit_channel(curves):
    model, data, prior = curves
    y = torch.full((1, 5, 2), torch.nan, dtype=data.grid.dtype)
    y[0, 2, 1] = 0.6
    obs = FunctionalData(data.grid, y, y.isfinite(), noise_variance=y / 10)
    with pytest.raises(ValueError, match="response channel"):
        make_functional_inverse_posterior(model, obs, prior)
    with pytest.raises(ValueError, match="observed nodes"):
        make_functional_inverse_posterior(model, obs, prior, channel=0)
    target = make_functional_inverse_posterior(model, obs, prior, channel=1)
    t = y.new_tensor([0.4])
    post = model.posterior(y.new_tensor([[0.4, 0.24]]))
    expected = Normal(post.mean, (post.variance + 0.06).sqrt()).log_prob(y[0, 2, 1])
    torch.testing.assert_close(target.log_likelihood(t), expected.squeeze())
    plugin = replace(target, marginalize_surrogate=False)
    torch.testing.assert_close(plugin.problem.evaluate(t).predicted, post.mean[0])


def test_measurement_noise_contract_and_support(curves):
    model, data, prior = curves
    r = torch.eye(5, dtype=data.grid.dtype)
    obs = replace(data, noise_variance=torch.zeros_like(data.values))
    with pytest.raises(ValueError, match="positive"):
        make_functional_inverse_posterior(model, obs, prior)
    for curve, noise in [(obs, r), (data, None)]:
        with pytest.raises(ValueError, match="exactly one"):
            make_functional_inverse_posterior(model, curve, prior, noise_covariance=noise)
    with pytest.raises(ValueError, match="full grid"):
        make_functional_inverse_posterior(model, data, prior, noise_covariance=r[:3, :3])
    with pytest.raises(ValueError, match="positive definite"):
        make_functional_inverse_posterior(model, data, prior, noise_covariance=-r)
    with pytest.raises(ValueError, match="dtype"):
        make_functional_inverse_posterior(model, data, prior, noise_covariance=r.float())
    with pytest.raises(ValueError, match="one observed curve"):
        make_functional_inverse_posterior(model, FunctionalData(data.grid, r), prior)
    with pytest.raises(ValueError, match="range"):
        BoTorchForward(model, coordinate_grid=data.grid)(r[0, :1])


def test_area_and_sensor_joint_observation(curves):
    model, data, _ = curves
    grid = data.grid[1:]
    forward = BoTorchForward(model, coordinate_grid=grid)
    eye = torch.eye(len(grid), dtype=grid.dtype)
    h = torch.stack([trapezoid_weights(grid), eye[0], eye[-1]])
    y = grid.new_tensor([0.7, torch.nan, 0.9])
    p = InverseProblem(
        parameter_dim=1,
        observed=y,
        mask=y.isfinite(),
        forward=forward,
        observation_operator=LinearObservation(h),
    )
    theta = grid.new_tensor([[0.23], [0.7]])
    result, cov = evaluate_surrogate(p, theta)
    native = forward.posterior(theta)
    area, area_cov = curve_integral_moments(native, grid)
    torch.testing.assert_close(result.predicted[..., :1], area)
    torch.testing.assert_close(cov[..., :1, :1], area_cov)
    torch.testing.assert_close(p.evaluate(theta).predicted, result.predicted)
    torch.testing.assert_close(cov[:, 0, 1], native.distribution.covariance_matrix[:, -1] @ h[0])
    assert result.indices.tolist() == [0, 2]
    expanded = replace(
        p,
        observed=grid.new_zeros(5),
        mask=None,
        observation_operator=LinearObservation(eye[[0, 1, 2, 3, 0]]),
    )
    with pytest.raises(MemoryError, match="400 bytes"):
        evaluate_surrogate(expanded, theta, max_covariance_bytes=300)
    with pytest.raises(ValueError, match="width"):
        LinearObservation(h[:, 1:])(grid)
    with pytest.raises(ValueError, match="finite"):
        LinearObservation(y[None])
    with pytest.raises(ValueError, match="dtype"):
        LinearObservation(h.float())(grid)


def test_mapped_curves_keep_cross_design_blocks(curves):
    model, data, _ = curves
    grid = data.grid[1:3]
    forward = BoTorchForward(
        model, input_map=lambda t: torch.stack((t, t + 0.1), -2), coordinate_grid=grid
    )
    y = grid.new_tensor([[0.4, torch.nan], [0.5, 0.6]])
    p = InverseProblem(parameter_dim=1, observed=y, mask=y.isfinite(), forward=forward)
    t = grid.new_tensor([0.35])
    result, cov = evaluate_surrogate(p, t)
    rows = grid.new_tensor([[0.35, 0.13], [0.45, 0.13], [0.45, 0.24]])
    native = model.posterior(rows)
    torch.testing.assert_close(result.predicted, native.mean[:, 0])
    torch.testing.assert_close(cov, native.distribution.covariance_matrix)
    assert cov[0, 1].abs() > 1e-6
    with pytest.raises(ValueError, match="one output vector"):
        evaluate_surrogate(replace(p, observation_operator=LinearObservation(grid[None])), t)
