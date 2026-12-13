import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from gpytorch.kernels import RBFKernel

from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.models import create_model
from robotorchan.optim.factory import create_optimizer
from robotorchan.physics import (
    EquationLibrary,
    PhysicsMean,
    calibration_laplace,
    calibration_predictive_moments,
    equation_calibration,
    fit_calibration_map,
    fit_sparse_equations,
)


def test_selected_equation_calibration():
    x = torch.linspace(-1, 1, 15, dtype=torch.double).unsqueeze(-1)
    library = EquationLibrary(["x"], ["1", "x", "x**2"])
    result = fit_sparse_equations(library, x, 1 + 2 * x, threshold=0.05)
    assert result.support.sum() == 2
    calibration_x = x.new_tensor([[-0.8], [-0.2], [0.3], [0.7]])
    observed = 1.2 + 1.8 * calibration_x.squeeze(-1)
    kernel = RBFKernel().double()

    def covariance(left, right, theta):
        return 0.1 * kernel(left, right).to_dense().detach()

    problem, initial = equation_calibration(
        library,
        result,
        calibration_x,
        observed,
        discrepancy_covariance=covariance,
        noise_variance=0.01,
        log_prior=lambda theta: -0.5 * theta.square().sum(),
    )
    design = library(calibration_x)[:, result.support[:, 0]]
    cov = covariance(calibration_x, calibration_x, initial)
    cov = cov + 0.01 * torch.eye(len(calibration_x), dtype=x.dtype)
    precision = torch.eye(2, dtype=x.dtype) + design.mT @ torch.linalg.solve(cov, design)
    expected = torch.linalg.solve(precision, design.mT @ torch.linalg.solve(cov, observed))
    fit = fit_calibration_map(problem, initial)
    torch.testing.assert_close(fit.mode, expected, atol=1e-5, rtol=1e-5)
    posterior = calibration_laplace(problem, fit.mode)
    torch.testing.assert_close(posterior.covariance_matrix, torch.linalg.inv(precision))
    query = x.new_tensor([[-0.5], [0.9]])
    draws = torch.stack((fit.mode - 0.1, fit.mode + 0.1))
    moments = calibration_predictive_moments(
        lambda theta: problem.conditional_prediction(query, theta), draws
    )
    assert (moments.parameter_covariance.diagonal() > 0).all()
    assert (moments.conditional_covariance.diagonal() > 0).all()


def test_symbolic_residual_gp_decisions():
    x = torch.linspace(0, 1, 12, dtype=torch.double).unsqueeze(-1)
    library = EquationLibrary(["x"], ["1", "x", "x**2"])
    result = fit_sparse_equations(library, x, -(x - 0.6).square(), threshold=0.01)
    train_x = x.new_tensor([[0.1], [0.4], [0.9]])
    train_y = -(train_x - 0.55).square()
    law = result.to_law(trainable=True)
    model = create_model(
        "SingleTaskGP",
        train_X=train_x,
        train_Y=train_y,
        train_Yvar=torch.full_like(train_y, 0.01),
        mean_module=PhysicsMean(law),
        outcome_transform=None,
    )
    model.train()
    loss = -model.make_mll()(model(train_x), train_y.squeeze(-1))
    loss.backward()
    assert all(p.raw_value.grad is not None for p in law.coefficients)
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    bounds = x.new_tensor([[0.0], [1.0]])
    optimize = create_optimizer("botorch")
    for acq in (qLogExpectedImprovement(model, best_f=train_y.max()), qPosteriorVariance(model)):
        query = x[:2].unsqueeze(-2).clone().requires_grad_()
        score = acq(query)
        assert torch.isfinite(torch.autograd.grad(score.sum(), query)[0]).all()
        point, value = optimize(acq, bounds, q=1, num_restarts=2, raw_samples=16)
        assert point.shape == (1, 1)
        assert torch.isfinite(value).all()
