import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.acquisition.knowledge_gradient import qMultiFidelityKnowledgeGradient
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.acquisition.utils import project_to_target_fidelity
from botorch.models import ModelListGP
from botorch.models.cost import AffineFidelityCostModel
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning
from gpytorch.kernels import RBFKernel

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.models import SingleTaskGP, SingleTaskMultiFidelityGP
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim import optimize_acqf, optimize_acqf_at_time
from robotorchan.physics import PhysicalCovarianceKernel, PhysicsMean


def test_physical_mean_with_nonlinear_candidate_constraint():
    train_x = torch.tensor([[0.1, 0.1], [0.3, 0.4], [0.5, 0.5]], dtype=torch.double)

    def physical(x):
        return x[..., 0] + x[..., 1]

    def feasible(x):
        return 0.64 - x.square().sum()

    train_y = physical(train_x)[:, None]
    model = SingleTaskGP(
        train_x,
        train_y,
        train_Yvar=torch.full_like(train_y, 0.01),
        mean_module=PhysicsMean(physical),
        outcome_transform=None,
    )
    model.eval()
    acquisition = LogExpectedImprovement(model, best_f=train_y.max())
    query = train_x.new_tensor([[[0.4, 0.3]]]).requires_grad_()
    gradient = torch.autograd.grad(acquisition(query).sum(), query)[0]
    assert torch.isfinite(gradient).all()
    bounds = train_x.new_tensor([[0.0, 0.0], [1.0, 1.0]])
    candidate, value = optimize_acqf(
        acquisition,
        bounds,
        q=1,
        num_restarts=2,
        raw_samples=None,
        batch_initial_conditions=train_x[:2, None, :],
        nonlinear_inequality_constraints=((feasible, True),),
        options={"maxiter": 40},
    )
    assert candidate.shape == (1, 2)
    assert torch.isfinite(value).all()
    assert feasible(candidate[0]) >= -1e-6
    assert (candidate >= bounds[0]).all() and (candidate <= bounds[1]).all()


def test_physical_multiobjective_logehvi():
    x = torch.tensor([[0.1], [0.5], [0.9]], dtype=torch.double)
    laws = (lambda z: z[..., 0], lambda z: 1 - z[..., 0])
    y = torch.stack([law(x) for law in laws], dim=-1)
    model = ModelListGP(
        *[
            SingleTaskGP(
                x,
                y[:, i : i + 1],
                train_Yvar=torch.full_like(y[:, i : i + 1], 0.01),
                mean_module=PhysicsMean(law),
                outcome_transform=None,
            )
            for i, law in enumerate(laws)
        ]
    ).eval()
    ref = x.new_tensor([-0.1, -0.1])
    acq = qLogExpectedHypervolumeImprovement(
        model,
        ref_point=ref.tolist(),
        partitioning=NondominatedPartitioning(ref_point=ref, Y=y),
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=3),
    )
    query = x.new_tensor([[[0.25], [0.75]]]).requires_grad_()
    score = acq(query)
    assert score.shape == (1,)
    assert torch.isfinite(torch.autograd.grad(score.sum(), query)[0]).all()
    candidate, value = optimize_acqf(
        acq,
        x.new_tensor([[0.0], [1.0]]),
        q=2,
        optimizer="sobol",
        raw_samples=32,
        seed=3,
    )
    assert candidate.shape == (2, 1)
    assert torch.isfinite(value).all()


def test_physical_multifidelity_cost_aware_kg():
    x = torch.tensor(
        [[0.1, 0.25], [0.5, 0.25], [0.9, 0.25], [0.2, 1.0], [0.8, 1.0]],
        dtype=torch.double,
    )

    def law(z):
        return -(z[..., 0] - 0.6).square() + 0.2 * (1 - z[..., 1])

    y = law(x)[:, None]
    model = SingleTaskMultiFidelityGP(
        x,
        y,
        data_fidelities=[1],
        mean_module=PhysicsMean(law),
        outcome_transform=None,
    ).eval()

    def project(z):
        return project_to_target_fidelity(z, d=2, target_fidelities={1: 1.0})

    cost = AffineFidelityCostModel(fidelity_weights={1: 4.0}, fixed_cost=1.0).to(x)
    acq = qMultiFidelityKnowledgeGradient(
        model,
        num_fantasies=4,
        current_value=model.posterior(project(x)).mean.max().detach(),
        cost_aware_utility=InverseCostWeightedUtility(cost),
        project=project,
    )
    augmented = x.new_tensor([[[0.4, 0.5], [0.2, 1.0], [0.4, 1.0], [0.6, 1.0], [0.8, 1.0]]])
    augmented.requires_grad_()
    score = acq(augmented)
    assert score.shape == (1,)
    assert torch.isfinite(score).all()
    assert torch.isfinite(torch.autograd.grad(score.sum(), augmented)[0]).all()
    torch.testing.assert_close(project(augmented)[..., 1], torch.ones_like(augmented[..., 1]))
    assert cost(x[:1]).item() < cost(x[-1:]).item()


def test_uncertain_physics_covariance_reaches_bo():
    x = torch.tensor([[0.1], [0.4], [0.7]], dtype=torch.double)

    def law(z):
        return 0.5 * z[..., 0]

    def covariance(a, b, *, diag):
        u, v = a[..., 0], b[..., 0]
        return 0.25 * (u * v if diag else u.unsqueeze(-1) * v.unsqueeze(-2))

    y = x.square()
    model = SingleTaskGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=PhysicsMean(law),
        covar_module=PhysicalCovarianceKernel(covariance) + RBFKernel(),
        outcome_transform=None,
    ).eval()
    query = x.new_tensor([[[0.9]]]).requires_grad_()
    acq = LogExpectedImprovement(model, best_f=y.max())
    score = acq(query)
    assert torch.isfinite(score).all()
    assert torch.isfinite(torch.autograd.grad(score.sum(), query)[0]).all()
    assert model.posterior(query).variance.min() > 0


@pytest.mark.parametrize("half_life", [None, 0.4])
def test_dynamic_physics_bo_excludes_unavailable_observations(half_life):
    x = torch.tensor([[0.0, 0.1], [0.2, 0.5], [0.3, 0.8], [0.9, 0.4]], dtype=torch.double)

    def law(z):
        return -(z[..., 1] - z[..., 0]).square()

    y = law(x)[:, None]
    arrival = x.new_tensor([0.0, 0.2, 0.8, 0.9])
    kwargs = dict(
        decision_time=0.4,
        available_times=arrival,
        train_Yvar=torch.full_like(y, 0.01),
        half_life=half_life,
        outcome_transform=None,
    )
    model = make_dynamic_gp(x, y, mean_module=PhysicsMean(law), **kwargs).eval()
    changed = y.clone()
    changed[2:] = 1000
    reference = make_dynamic_gp(x, changed, mean_module=PhysicsMean(law), **kwargs).eval()
    query = x.new_tensor([[0.6, 0.2], [0.6, 0.7]])
    torch.testing.assert_close(model.posterior(query).mean, reference.posterior(query).mean)
    torch.testing.assert_close(model.posterior(query).variance, reference.posterior(query).variance)
    torch.testing.assert_close(model.mean_module(query), law(query))
    acq = make_dynamic_acquisition(model, method="ei", reference_X=query)
    candidate, value = optimize_acqf_at_time(
        acq,
        x.new_tensor([[0.0, 0.0], [1.0, 1.0]]),
        decision_time=0.4,
        target_time=0.6,
        optimizer="sobol",
        raw_samples=32,
        seed=4,
    )
    torch.testing.assert_close(candidate[:, 0], x.new_full((1,), 0.6))
    assert torch.isfinite(value).all()
