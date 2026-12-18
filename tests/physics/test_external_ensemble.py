import pytest
import torch
from botorch.acquisition.monte_carlo import qExpectedImprovement
from botorch.sampling.index_sampler import IndexSampler
from gpytorch.kernels import RBFKernel

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.physics import ExternalPhysicsEnsemble, PhysicalCovarianceKernel, PhysicsMean


def members(x):
    y = x[..., :1]
    return torch.stack((y, 2 * y, 3 * y), dim=-3)


def test_external_ensemble_joint_predictions_and_gradients():
    model = ExternalPhysicsEnsemble(members)
    x = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]], requires_grad=True)
    posterior = model.posterior(x)
    torch.testing.assert_close(posterior.mean, 2 * x)
    torch.testing.assert_close(posterior.variance, x.square())
    posterior.mean.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2))
    torch.testing.assert_close(model.posterior(x).values, posterior.values)


def test_external_ensemble_output_selection():
    model = ExternalPhysicsEnsemble(
        lambda x: torch.cat((members(x), -members(x)), dim=-1), num_outputs=2
    )
    x = torch.ones(2, 1, dtype=torch.double)
    torch.testing.assert_close(model.posterior(x, output_indices=[1]).mean, -2 * x)


def test_external_ensemble_rejects_invalid_predictions():
    x = torch.ones(2, 1)
    model = ExternalPhysicsEnsemble(lambda x: x.unsqueeze(-3))
    with pytest.raises(ValueError, match="ensemble values"):
        model.posterior(x)
    with pytest.raises(NotImplementedError, match="latent"):
        ExternalPhysicsEnsemble(members).posterior(x, observation_noise=True)


def test_external_ensemble_sample_based_bo():
    model = ExternalPhysicsEnsemble(members)
    sampler = IndexSampler(sample_shape=torch.Size([64]), seed=3)
    acq = qExpectedImprovement(model, best_f=0.5, sampler=sampler)
    x = torch.tensor([[[0.2], [0.4]], [[0.6], [0.8]]], dtype=torch.double)
    x.requires_grad_()
    values = acq(x)
    assert values.shape == (2,)
    assert values[1] > values[0]
    assert torch.isfinite(torch.autograd.grad(values.sum(), x)[0]).all()
    candidate, score = optimize_acqf(
        acq,
        x.new_tensor([[0.0], [1.0]]),
        q=2,
        optimizer="sobol",
        raw_samples=32,
        seed=4,
    )
    assert candidate.shape == (2, 1)
    assert ((candidate >= 0) & (candidate <= 1)).all()
    assert torch.isfinite(score).all()


def test_external_mean_reuses_existing_gp():
    external = ExternalPhysicsEnsemble(members)

    def law(x):
        return external.posterior(x).mean.squeeze(-1)

    x = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.double)
    y = 2 * x + 0.1 * x.square()
    gp = SingleTaskGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=PhysicsMean(law),
        outcome_transform=None,
    ).eval()
    query = x.new_tensor([[0.2], [0.8]]).requires_grad_()
    posterior = gp.posterior(query)
    assert posterior.mean.shape == (2, 1)
    assert torch.isfinite(posterior.variance).all()
    assert torch.isfinite(torch.autograd.grad(posterior.mean.sum(), query)[0]).all()


def test_external_covariance_matches_joint_sample_moments():
    model = ExternalPhysicsEnsemble(members)
    x = torch.tensor([[[0.2], [0.4]], [[0.6], [0.8]]], dtype=torch.double)
    y = x.new_tensor([[0.3], [0.9], [1.0]])
    x.requires_grad_()
    covariance = model.physical_covariance(x, y)
    torch.testing.assert_close(covariance, x @ y.transpose(-1, -2))
    diagonal = model.physical_covariance(x, x, diag=True)
    torch.testing.assert_close(diagonal, model.posterior(x).variance.squeeze(-1))
    torch.testing.assert_close(model.physical_mean(x), 2 * x.squeeze(-1))
    assert torch.isfinite(torch.autograd.grad(covariance.sum(), x)[0]).all()


def test_external_moment_gp_conditions_physical_and_residual_uncertainty():
    external = ExternalPhysicsEnsemble(members)
    x = torch.tensor([[0.2], [0.5], [0.9]], dtype=torch.double)
    y = 2 * x + 0.1 * x.square()
    physical = PhysicalCovarianceKernel(external.physical_covariance)
    kernel = physical + RBFKernel()
    gp = SingleTaskGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=PhysicsMean(external.physical_mean),
        covar_module=kernel,
        outcome_transform=None,
    ).eval()
    query = x.new_tensor([[0.3], [0.7]]).requires_grad_()
    prior = kernel(query).to_dense()
    posterior = gp.posterior(query)
    assert (posterior.variance.squeeze(-1) < prior.diagonal()).all()
    assert torch.isfinite(torch.autograd.grad(posterior.mean.sum(), query)[0]).all()
