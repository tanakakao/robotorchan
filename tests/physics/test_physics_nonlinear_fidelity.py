import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.acquisition.knowledge_gradient import qMultiFidelityKnowledgeGradient
from botorch.models.cost import AffineFidelityCostModel
from gpytorch.kernels import RBFKernel

from robotorchan.acquisition import qJointExpectedPredictiveInformationGain
from robotorchan.models import SingleTaskGP, SingleTaskMultiFidelityGP
from robotorchan.physics import (
    NonlinearFidelityPredictor,
    PhysicsMean,
    nonlinear_fidelity_training_inputs,
)


def test_nonlinear_fidelity_paths_preserve_uncertainty():
    x = torch.linspace(0.1, 0.9, 5, dtype=torch.double).unsqueeze(-1)
    low = SingleTaskGP(
        x, x, train_Yvar=torch.full_like(x, 0.02), outcome_transform=None
    )
    augmented = nonlinear_fidelity_training_inputs(x, lambda u: u)
    high = SingleTaskGP(
        augmented,
        x.square(),
        train_Yvar=torch.full_like(x, 0.01),
        mean_module=PhysicsMean(lambda u: u[..., -1].square()),
        covar_module=RBFKernel(),
        outcome_transform=None,
    )
    predictor = NonlinearFidelityPredictor([low, high]).eval()
    query = x[:2].clone().requires_grad_()
    noise = torch.randn(2, 64, 2, dtype=x.dtype, generator=torch.Generator().manual_seed(21))
    paths = predictor.sample_paths(query, num_samples=64, base_samples=noise)
    assert paths.shape == (64, 2, 1)
    torch.testing.assert_close(
        paths, predictor.sample_paths(query, num_samples=64, base_samples=noise)
    )
    low_paths = predictor.sample_paths(
        query, num_samples=64, target_level=0, base_samples=noise[:1]
    )
    design = query.expand(64, -1, -1)
    conditional_mean = high.posterior(torch.cat((design, low_paths), dim=-1)).mean
    zero_high_noise = torch.stack((noise[0], torch.zeros_like(noise[1])))
    torch.testing.assert_close(
        predictor.sample_paths(query, num_samples=64, base_samples=zero_high_noise),
        conditional_mean,
    )
    assert conditional_mean.var(dim=0).min() > 0
    assert torch.isfinite(torch.autograd.grad(paths.mean(), query)[0]).all()
    with pytest.raises(ValueError, match="Target level"):
        predictor.sample_paths(query, target_level=2)


def test_physics_multifidelity_target_decisions():
    x = torch.tensor(
        [[0.1, 0.5], [0.5, 0.5], [0.9, 1.0], [0.3, 1.0]], dtype=torch.double
    )

    def physics(u):
        return u[..., 0] + 0.2 * (1 - u[..., 1])

    y = physics(x).unsqueeze(-1) + 0.1 * x[:, :1].square()
    model = SingleTaskMultiFidelityGP(
        x, y, data_fidelities=[1], mean_module=PhysicsMean(physics), outcome_transform=None
    )
    model.eval()
    target = x.new_tensor([[0.2, 1.0], [0.7, 1.0]])
    candidates = x.new_tensor([[[0.4, 0.5]], [[0.4, 1.0]]]).requires_grad_()
    al = qJointExpectedPredictiveInformationGain(model, target, observation_noise=0.01)
    information = al(candidates)
    assert information.shape == (2,)
    assert torch.isfinite(information).all()
    assert (information >= -1e-10).all()
    assert torch.isfinite(torch.autograd.grad(information.sum(), candidates)[0]).all()
    ei = LogExpectedImprovement(model, best_f=y[x[:, 1] == 1].max())
    assert torch.isfinite(ei(target.unsqueeze(-2))).all()

    def project(u):
        return torch.cat((u[..., :1], torch.ones_like(u[..., 1:])), dim=-1)

    kg = qMultiFidelityKnowledgeGradient(
        model,
        num_fantasies=2,
        current_value=model.posterior(target).mean.max().detach(),
        cost_aware_utility=InverseCostWeightedUtility(
            cost_model=AffineFidelityCostModel(fidelity_weights={1: 1.0}, fixed_cost=0.1)
        ),
        project=project,
    )
    augmented = x.new_tensor([[[0.4, 0.5], [0.2, 1.0], [0.7, 1.0]]])
    assert torch.isfinite(kg(augmented)).all()
