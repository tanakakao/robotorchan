import torch
from botorch.acquisition.analytic import LogExpectedImprovement

from robotorchan.models import SingleTaskGP
from robotorchan.optim import optimize_acqf
from robotorchan.physics import PhysicsMean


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
