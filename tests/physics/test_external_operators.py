"""Integration of external operator predictions with the existing physics API."""

import torch
from gpytorch.kernels import RBFKernel
from torch import nn

from robotorchan.acquisition.active_learning.epig import qJointExpectedPredictiveInformationGain
from robotorchan.models import SingleTaskGP
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.physics import ExternalPhysicsEnsemble, PhysicalCovarianceKernel, PhysicsMean


class _DeepONet(nn.Module):
    """Small branch/trunk network for a parameterized periodic field."""

    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(nn.Linear(2, 12), nn.Tanh(), nn.Linear(12, 8))
        self.trunk = nn.Sequential(nn.Linear(2, 12), nn.Tanh(), nn.Linear(12, 8))

    def forward(self, x):
        phase = 2 * torch.pi * x[..., 2:]
        coordinates = torch.cat((phase.cos(), phase.sin()), dim=-1)
        return (self.branch(x[..., :2]) * self.trunk(coordinates)).sum(-1, keepdim=True)


class _FourierOperator(nn.Module):
    """Truncated spectral operator with continuous Fourier reconstruction."""

    def __init__(self):
        super().__init__()
        self.register_buffer("grid", torch.arange(16) / 16)
        self.gain = nn.Parameter(torch.ones(2))

    def forward(self, x):
        a, b, position = x.unbind(-1)
        angle = 2 * torch.pi * self.grid
        field = a[..., None] * angle.cos() + b[..., None] * (2 * angle).sin()
        spectrum = torch.fft.rfft(field, dim=-1)
        phase = 2 * torch.pi * position
        low = (spectrum[..., 1] * torch.exp(1j * phase)).real
        high = (spectrum[..., 2] * torch.exp(2j * phase)).real
        return ((self.gain[0] * low + self.gain[1] * high) / 8).unsqueeze(-1)


def _target(x):
    a, b, position = x.unbind(-1)
    phase = 2 * torch.pi * position
    return (0.8 * a * phase.cos() + 0.3 * b * (2 * phase).sin()).unsqueeze(-1)


def _train_members(factory, *, num_points=96, steps=250, loss_function=None):
    models = nn.ModuleList()
    with torch.random.fork_rng(devices=[]):
        for seed in (13, 29, 41):
            torch.manual_seed(seed)
            x = torch.rand(num_points, 3, dtype=torch.double)
            model = factory().double()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
            for _ in range(steps):
                loss = (
                    (model(x) - _target(x)).square().mean()
                    if loss_function is None
                    else loss_function(model, x)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            models.append(model.eval().requires_grad_(False))
    return models


def _check_operator(factory, tolerance, **training_options):
    members = _train_members(factory, **training_options)

    def predict(x):
        return torch.stack([member(x) for member in members], dim=-3)

    external = ExternalPhysicsEnsemble(predict)
    generator = torch.Generator().manual_seed(77)
    query = torch.rand(2, 9, 3, generator=generator, dtype=torch.double).requires_grad_()
    posterior = external.posterior(query)
    assert posterior.values.shape == (2, 3, 9, 1)
    assert (posterior.mean - _target(query)).square().mean().sqrt() < tolerance
    covariance = external.physical_covariance(query, query)
    torch.testing.assert_close(
        covariance.diagonal(dim1=-2, dim2=-1), posterior.variance.squeeze(-1)
    )
    torch.testing.assert_close(
        external.posterior(query[..., :3, :]).values, posterior.values[..., :3, :]
    )
    assert torch.isfinite(torch.autograd.grad(posterior.mean.sum(), query)[0]).all()

    train_x = query.detach()[0, :5]
    train_y = _target(train_x) + 0.03 * train_x[:, :1]
    gp = SingleTaskGP(
        train_x,
        train_y,
        train_Yvar=torch.full_like(train_y, 0.01),
        mean_module=PhysicsMean(external.physical_mean),
        covar_module=PhysicalCovarianceKernel(external.physical_covariance) + RBFKernel(),
        outcome_transform=None,
    ).eval()
    acq = qJointExpectedPredictiveInformationGain(
        gp, target_X=query.detach()[1], observation_noise=0.01
    )
    candidate, score = optimize_acqf(
        acq,
        train_x.new_tensor([[0.0] * 3, [1.0] * 3]),
        q=2,
        optimizer="sobol",
        raw_samples=16,
        seed=17,
    )
    assert candidate.shape == (2, 3)
    assert ((candidate >= 0) & (candidate <= 1)).all()
    assert torch.isfinite(score).all()


def test_trained_deeponet_integration():
    _check_operator(_DeepONet, 0.15, num_points=256, steps=400)


def test_trained_fourier_operator_integration():
    _check_operator(_FourierOperator, 0.005)


def _periodic_pde_loss(model, x):
    # Solve (I - d²/dz²)u = f for a family of periodic input fields.
    # Scale the residual by mode-independent constants for stable optimization.
    points = x.detach().requires_grad_()
    u = model(points)
    first = torch.autograd.grad(u.sum(), points, create_graph=True)[0][..., 2]
    second = torch.autograd.grad(first.sum(), points, create_graph=True)[0][..., 2]
    a, b, z = points.unbind(-1)
    phase = 2 * torch.pi * z
    omega = 2 * torch.pi
    forcing = (
        0.8 * (1 + omega**2) * a * phase.cos()
        + 0.3 * (1 + 4 * omega**2) * b * (2 * phase).sin()
    )
    return ((u.squeeze(-1) - second - forcing) / (1 + omega**2)).square().mean()


def test_physics_informed_fourier_operator_integration():
    _check_operator(_FourierOperator, 0.005, loss_function=_periodic_pde_loss)
