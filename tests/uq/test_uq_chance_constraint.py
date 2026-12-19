import pytest
import torch
from botorch.acquisition.monte_carlo import qExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import InputPerturbation
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.objectives import ChanceConstraint, Expectation
from robotorchan.uncertainty import UniformPerturbation


def test_chance_constraint_semantics():
    values = torch.tensor([-1.0, 0.0, 1.0, 2.0], dtype=torch.double)
    upper = ChanceConstraint(0.0, 0.25)
    lower = ChanceConstraint(0.0, 0.25, upper=False)
    torch.testing.assert_close(upper(values), values.new_tensor(0.25))
    torch.testing.assert_close(lower(values), values.new_tensor(0.0))
    smooth = ChanceConstraint(0.0, 0.25, temperature=0.1)
    values.requires_grad_(True)
    assert (torch.autograd.grad(smooth(values), values)[0] > 0).all()
    with pytest.raises(ValueError):
        ChanceConstraint(0.0, 1.1)


def test_native_mc_acquisition_with_fixed_scenario_offsets():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    center = x.new_tensor([[0.5]])
    torch.manual_seed(12)
    offsets = UniformPerturbation(0.1, dims=[0]).sample(center, 4) - center.unsqueeze(-2)
    model = SingleTaskGP(
        x,
        torch.cat((x, x.square()), dim=-1),
        input_transform=InputPerturbation(perturbation_set=offsets.squeeze(0)),
    ).eval()
    risk = ChanceConstraint(0.5, 0.25, temperature=0.05)
    objective = GenericMCObjective(
        lambda samples, X=None: Expectation()(samples[..., 0]).unsqueeze(-1)
    )

    def constraint(samples):
        return risk(samples[..., 1]).unsqueeze(-1)

    acquisition = qExpectedImprovement(
        model,
        best_f=0.1,
        sampler=SobolQMCNormalSampler(torch.Size([32]), seed=12),
        objective=objective,
        constraints=[constraint],
    )
    # The four scenario points represent one design, not four independent decisions.
    design = x.new_tensor([[[0.4]], [[0.8]]]).requires_grad_(True)
    scores = acquisition(design)
    assert scores.shape == (2,)
    assert torch.isfinite(scores).all()
    assert torch.isfinite(torch.autograd.grad(scores.sum(), design)[0]).all()


def test_native_mc_acquisition_with_two_designs_and_scenario_groups():
    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    offsets = x.new_tensor([[-0.1], [0.0], [0.1]])
    model = SingleTaskGP(
        x,
        torch.cat((x, x.square()), dim=-1),
        input_transform=InputPerturbation(perturbation_set=offsets),
    ).eval()
    risk = ChanceConstraint(0.5, 0.25, temperature=0.05)

    def objective(samples, X=None):
        return Expectation()(samples[..., 0].unflatten(-1, (-1, len(offsets))))

    def constraint(samples):
        return risk(samples[..., 1].unflatten(-1, (-1, len(offsets))))

    # Native MC constraints allocate feasibility at the expanded scenario axis.
    # Aggregate per-design improvement and feasibility together before q reduction.
    def feasible_improvement(samples, X=None):
        improvement = (objective(samples, X) - 0.1).clamp_min(0)
        return improvement * torch.sigmoid(-constraint(samples) / 0.01)

    acquisition = qExpectedImprovement(
        model,
        best_f=0.0,
        sampler=SobolQMCNormalSampler(torch.Size([32]), seed=12),
        objective=GenericMCObjective(feasible_improvement),
    )
    designs = x.new_tensor([[[0.3], [0.6]], [[0.4], [0.8]]]).requires_grad_(True)
    samples = acquisition.sampler(model.posterior(designs))
    assert objective(samples).shape == (32, 2, 2)
    assert constraint(samples).shape == (32, 2, 2)
    expected = feasible_improvement(samples).amax(dim=-1).mean(dim=0)
    scores = acquisition(designs)
    torch.testing.assert_close(scores, expected)
    assert scores.shape == (2,)
    assert torch.isfinite(scores).all()
    assert torch.isfinite(torch.autograd.grad(scores.sum(), designs)[0]).all()
