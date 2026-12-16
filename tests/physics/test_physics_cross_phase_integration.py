"""Cross-phase physical ensemble, coordinate and exact GP regression."""

import torch
from botorch.acquisition.analytic import UpperConfidenceBound
from gpytorch.kernels import RBFKernel

from robotorchan.models import create_model
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.physics import (
    ExternalPhysicsEnsemble,
    PhysicalCovarianceKernel,
    PhysicsMean,
    make_physics_transforms,
)


def test_external_physical_prior_affine_coordinates_and_native_decisions():
    x = torch.tensor([[10.0], [14.0], [20.0]], dtype=torch.double)
    y = 2 * x + 0.1 * x.sin()
    noise = torch.full_like(y, 0.04)

    def predict(u):
        baseline = 2 * u
        return torch.stack((baseline - 0.1 * u, baseline, baseline + 0.1 * u), dim=-3)

    external = ExternalPhysicsEnsemble(predict)
    coordinates, input_transform, outcome_transform = make_physics_transforms(x, y)
    residual = RBFKernel()
    residual.lengthscale = 0.4
    model = create_model(
        "SingleTaskGP",
        train_X=x,
        train_Y=y,
        train_Yvar=noise,
        mean_module=PhysicsMean(external.physical_mean, coordinates=coordinates),
        covar_module=PhysicalCovarianceKernel(
            external.physical_covariance, coordinates=coordinates
        )
        + residual,
        input_transform=input_transform,
        outcome_transform=outcome_transform,
    ).eval()

    def covariance(a, b):
        za = (a - coordinates.input_offset) / coordinates.input_scale
        zb = (b - coordinates.input_offset) / coordinates.input_scale
        return (
            external.physical_covariance(a, b)
            + coordinates.output_scale.square() * residual(za, zb).to_dense()
        )

    query = x.new_tensor([[12.0], [18.0], [22.0]]).requires_grad_()
    k = covariance(x, x) + torch.diag(noise.squeeze(-1))
    cross = covariance(query, x)
    expected_mean = external.physical_mean(query) + (
        cross @ torch.linalg.solve(k, y - external.physical_mean(x).unsqueeze(-1))
    ).squeeze(-1)
    expected_covariance = covariance(query, query) - cross @ torch.linalg.solve(k, cross.mT)
    posterior = model.posterior(query)
    torch.testing.assert_close(posterior.mean.squeeze(-1), expected_mean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        posterior.mvn.covariance_matrix, expected_covariance, atol=1e-6, rtol=1e-6
    )
    gradient = torch.autograd.grad(posterior.mean.sum(), query)[0]
    assert torch.isfinite(gradient).all()
    candidate, value = optimize_acqf(
        UpperConfidenceBound(model, beta=0.2),
        x.new_tensor([[10.0], [22.0]]),
        q=1,
        optimizer="sobol",
        raw_samples=16,
        seed=17,
    )
    assert candidate.shape == (1, 1)
    assert ((candidate >= 10) & (candidate <= 22)).all()
    assert torch.isfinite(value).all()
