"""Nonlocal integral, flux and conservation observations with native GPs."""

import pytest
import torch
from gpytorch.kernels import ScaleKernel
from gpytorch.means import ZeroMean

from robotorchan.models import SingleTaskGP
from robotorchan.physics import (
    AffinePhysicsCoordinates,
    DifferentialPhysicsMean,
    DirectionalDerivativeRBFKernel,
    LinearOperatorKernel,
    LinearOperatorMean,
    combine_operator_inputs,
    local_operator_inputs,
    pad_operator_inputs,
    quadrature_operator_inputs,
    quadrature_operator_targets,
    trapezoid_weights,
)


def test_quadrature_physical_units_and_flux():
    physical = torch.tensor([[1.0, 1.2, 1.7, 2.0]], dtype=torch.double)
    coords = AffinePhysicsCoordinates(
        input_offset=1.0, input_scale=2.0, output_offset=3.0, output_scale=4.0
    )
    nodes = ((physical - 1) / 2).unsqueeze(-1)
    weights = trapezoid_weights(physical)
    torch.testing.assert_close(weights.sum(-1), physical.new_ones(1))
    base = DifferentialPhysicsMean(
        lambda u: 2 * u[..., 0] + 1, spatial_dim=1, directional=True, coordinates=coords
    )
    mean = LinearOperatorMean(base, terms=4, feature_dim=4)
    integral = quadrature_operator_inputs(nodes, weights)
    target, noise = quadrature_operator_targets(
        physical.new_tensor([[4.0]]), weights, coords, variance=physical.new_tensor([[0.16]])
    )
    torch.testing.assert_close(mean(integral), target.squeeze(-1))
    torch.testing.assert_close(noise, physical.new_tensor([[0.01]]))
    flux = quadrature_operator_inputs(nodes, weights, directions=torch.ones_like(nodes))
    flux_value = physical.new_tensor([[2.0]])
    target, _ = quadrature_operator_targets(flux_value, weights, coords, flux=True)
    torch.testing.assert_close(mean(flux), target.squeeze(-1))


def test_signed_balance_and_padding():
    x = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    nodes = x.unsqueeze(0)
    mass = quadrature_operator_inputs(nodes, trapezoid_weights(x.T))
    value = local_operator_inputs(x[:1], value=1.0)
    padded = pad_operator_inputs(value, feature_dim=4, terms=5)
    base = DifferentialPhysicsMean(lambda u: u[..., 0] + 1, spatial_dim=1, directional=True)
    mean = LinearOperatorMean(base, terms=5, feature_dim=4)
    torch.testing.assert_close(mean(padded), x.new_tensor([1.0]))
    balance = combine_operator_inputs((mass, value), x.new_tensor([[1.0, -1.0]]), feature_dim=4)
    torch.testing.assert_close(mean(balance), x.new_tensor([0.5]))
    kernel = LinearOperatorKernel(DirectionalDerivativeRBFKernel(1), terms=5, feature_dim=4)
    joint = torch.cat([padded, balance])
    cov = kernel(joint).to_dense()
    torch.testing.assert_close(kernel(joint, diag=True), cov.diagonal())
    assert torch.linalg.eigvalsh(cov).min() >= -1e-10
    with pytest.raises(ValueError, match="truncate"):
        pad_operator_inputs(value, feature_dim=4, terms=2)
    with pytest.raises(ValueError, match="increasing"):
        trapezoid_weights(x.flip(0).T)


def test_integral_conditioning_reduces_total_uncertainty():
    x = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
    values = x[:2]
    train_x = pad_operator_inputs(local_operator_inputs(values, value=1.0), feature_dim=4, terms=5)
    kernel = LinearOperatorKernel(DirectionalDerivativeRBFKernel(1), terms=5, feature_dim=4)
    model = SingleTaskGP(
        train_x,
        values + 1,
        train_Yvar=torch.full_like(values, 1e-4),
        covar_module=ScaleKernel(kernel),
        mean_module=ZeroMean(),
        outcome_transform=None,
    )
    query = quadrature_operator_inputs(x.unsqueeze(0), trapezoid_weights(x.T))
    before = model.posterior(query)
    y = x.new_tensor([[1.5]])
    updated = model.condition_on_observations(X=query, Y=y, noise=torch.full_like(y, 1e-5))
    after = updated.posterior(query)
    assert (after.variance < before.variance).all()
    assert (after.mean - y).abs().max() < 0.01
