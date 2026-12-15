"""Exercise the external physics interface with genuinely trained PINNs."""

import torch
from gpytorch.kernels import RBFKernel
from torch import nn

from robotorchan.acquisition.active_learning.epig import qJointExpectedPredictiveInformationGain
from robotorchan.models import SingleTaskGP
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.physics import ExternalPhysicsEnsemble, PhysicalCovarianceKernel, PhysicsMean


def _train_pinn_members():
    # Solve u''(x) = -2, u(0) = u(1) = 0. The exact solution is x(1-x).
    # The architecture satisfies the boundary conditions exactly.
    collocation = torch.linspace(0, 1, 17, dtype=torch.double).unsqueeze(-1)
    networks = nn.ModuleList()
    with torch.random.fork_rng(devices=[]):
        for seed in (3, 7, 11):
            torch.manual_seed(seed)
            network = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1)).double()
            optimizer = torch.optim.Adam(network.parameters(), lr=0.025)
            for _ in range(180):
                x = collocation.detach().requires_grad_()
                u = x * (1 - x) * network(x)
                first = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
                second = torch.autograd.grad(first.sum(), x, create_graph=True)[0]
                loss = (second + 2).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            networks.append(network.eval().requires_grad_(False))
    return networks


def test_trained_pinn_ensemble_and_physical_gp_active_learning():
    networks = _train_pinn_members()

    def predict(x):
        return torch.stack([x * (1 - x) * net(x) for net in networks], dim=-3)

    model = ExternalPhysicsEnsemble(predict)
    grid = torch.linspace(0, 1, 31, dtype=torch.double).unsqueeze(-1)
    exact = grid * (1 - grid)
    posterior = model.posterior(grid)
    assert posterior.values.shape == (3, 31, 1)
    assert (posterior.mean - exact).square().mean().sqrt() < 0.03
    torch.testing.assert_close(posterior.values[:, [0, -1]], torch.zeros(3, 2, 1).double())
    covariance = model.physical_covariance(grid, grid)
    torch.testing.assert_close(covariance.diagonal(), posterior.variance.squeeze(-1))

    # Treat the learned physical law as a prior, not as observed experimental data.
    train_x = grid[[3, 15, 27]]
    train_y = train_x * (1 - train_x) + 0.05 * train_x.sin()
    gp = SingleTaskGP(
        train_x,
        train_y,
        train_Yvar=torch.full_like(train_y, 0.001),
        mean_module=PhysicsMean(model.physical_mean),
        covar_module=PhysicalCovarianceKernel(model.physical_covariance) + RBFKernel(),
        outcome_transform=None,
    ).eval()
    acq = qJointExpectedPredictiveInformationGain(gp, target_X=grid[::3], observation_noise=0.001)
    query = grid[[5, 20]].unsqueeze(0).requires_grad_()
    value = acq(query)
    assert value.shape == (1,)
    assert torch.isfinite(value).all()
    assert torch.isfinite(torch.autograd.grad(value.sum(), query)[0]).all()
    candidate, score = optimize_acqf(
        acq,
        grid.new_tensor([[0.0], [1.0]]),
        q=2,
        optimizer="sobol",
        raw_samples=16,
        seed=9,
    )
    assert candidate.shape == (2, 1)
    assert ((candidate >= 0) & (candidate <= 1)).all()
    assert torch.isfinite(score).all()
