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


def test_bayesian_physics_last_layer_posterior_samples():
    # A physics-informed neural feature map with a Gaussian last layer.
    # Condition the weights on noisy observations of -u'' = 2.
    def features(x):
        z = x * (1 - x)
        return torch.cat((z, z * (2 * x - 1)), dim=-1)

    x = torch.linspace(0.1, 0.9, 9, dtype=torch.double).unsqueeze(-1)
    operator = torch.cat((2 * torch.ones_like(x), 12 * x - 6), dim=-1)
    noise = 0.25
    precision = torch.eye(2, dtype=x.dtype) + operator.T @ operator / noise
    covariance = torch.linalg.inv(precision)
    mean = torch.linalg.solve(precision, operator.T @ torch.full_like(x, 2) / noise)
    generator = torch.Generator().manual_seed(21)
    # Fixed posterior weight draws preserve function identities across queries.
    base = torch.randn(512, 2, generator=generator, dtype=x.dtype)
    weights = mean.T + base @ torch.linalg.cholesky(covariance).T

    def predict(query):
        return (features(query) @ weights.T).transpose(-1, -2).unsqueeze(-1)

    model = ExternalPhysicsEnsemble(predict)
    query = x.new_tensor([[[0.2], [0.7]], [[0.3], [0.8]]]).requires_grad_()
    phi = features(query)
    posterior = model.posterior(query)
    torch.testing.assert_close(posterior.mean, phi @ mean, atol=0.004, rtol=0.0)
    expected = phi @ covariance @ phi.transpose(-1, -2)
    actual = model.physical_covariance(query, query)
    torch.testing.assert_close(actual, expected, atol=0.00015, rtol=0.2)
    torch.testing.assert_close(
        model.posterior(query[..., :1, :]).values,
        posterior.values[..., :1, :],
    )
    assert torch.isfinite(torch.autograd.grad(actual.sum(), query)[0]).all()
    assert covariance.trace() < 2
