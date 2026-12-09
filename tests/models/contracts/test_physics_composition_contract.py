"""Phase 1: verify composition before introducing physical model classes."""

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from gpytorch.kernels import RBFKernel
from gpytorch.means import Mean

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.standard.variational import SingleTaskVariationalGP


class LinearPhysicalMean(Mean):
    """A deterministic physical baseline in model coordinates."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * x[..., 0]


def test_exact_physical_mean_and_acquisition_gradient():
    x = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    y = 2.0 * x + 0.1 * torch.sin(x)
    model = SingleTaskGP(
        train_X=x,
        train_Y=y,
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=LinearPhysicalMean(),
        covar_module=RBFKernel(),
        outcome_transform=None,
    )
    model.eval()
    query = torch.tensor([[[0.6]], [[0.8]]], dtype=torch.double, requires_grad=True)
    posterior = model.posterior(query)
    assert posterior.mean.shape == (2, 1, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    acquisition = qLogExpectedImprovement(model=model, best_f=y.max())
    value = acquisition(query)
    gradient = torch.autograd.grad(value.sum(), query)[0]
    assert value.shape == (2,)
    assert torch.isfinite(gradient).all()


def test_variational_physical_mean_composition():
    x = torch.linspace(0.0, 1.0, 6, dtype=torch.double).unsqueeze(-1)
    y = 2.0 * x
    model = SingleTaskVariationalGP(
        train_X=x,
        train_Y=y,
        mean_module=LinearPhysicalMean(),
        covar_module=RBFKernel(),
        inducing_points=3,
    )
    model.fit(epochs=2)
    posterior = model.posterior(x[:2])
    assert posterior.mean.shape == (2, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
