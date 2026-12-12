import torch
from botorch.acquisition.analytic import LogExpectedImprovement, PosteriorStandardDeviation
from botorch.optim import optimize_acqf
from gpytorch.kernels import RBFKernel

from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicsMean, fit_calibration_map


def test_calibrated_mean_standard_acquisitions():
    x = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    y = 2 * x[:, 0] + 0.1 * torch.sin(4 * x[:, 0])

    def density(theta):
        residual = y - theta[0] * x[:, 0]
        return -residual.square().sum() / 0.02 - theta.square().sum() / 20

    estimate = fit_calibration_map(density, x.new_zeros(1)).mode

    def physical_mean(inputs):
        return estimate[0] * inputs[..., 0]

    model = SingleTaskGP(
        train_X=x,
        train_Y=y.unsqueeze(-1),
        train_Yvar=torch.full_like(x, 0.01),
        mean_module=PhysicsMean(physical_mean),
        covar_module=RBFKernel(),
        outcome_transform=None,
    )
    model.eval()
    bounds = x.new_tensor([[0.0], [1.0]])
    for acquisition in (
        LogExpectedImprovement(model, best_f=y.max()),
        PosteriorStandardDeviation(model),
    ):
        candidate, value = optimize_acqf(
            acquisition, bounds, q=1, num_restarts=2, raw_samples=8
        )
        assert candidate.shape == (1, 1)
        assert ((candidate >= 0) & (candidate <= 1)).all()
        assert torch.isfinite(value).all()
