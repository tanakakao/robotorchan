import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from gpytorch.kernels import RBFKernel

from robotorchan.acquisition.active_learning.particle_information import (
    gaussian_mixture_information_gain,
    make_model_discrimination_information_gain,
    update_gaussian_hypothesis_log_weights,
)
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


def test_calibrated_equation_discrimination_with_unequal_draw_counts():
    x = torch.linspace(-1, 1, 15, dtype=torch.double).unsqueeze(-1)
    library = EquationLibrary(["x"], ["1", "x", "x**2"])
    linear = fit_sparse_equations(library, x, x, threshold=0.05)
    quadratic = fit_sparse_equations(library, x, x + x.square(), threshold=0.05)
    history = x.new_tensor([[0.0]])
    observed = x.new_zeros(1)

    def discrepancy(left, right, theta):
        return 0.001 * (-(left - right.mT).square()).exp()

    problems = [
        equation_calibration(
            library,
            result,
            history,
            observed,
            discrepancy_covariance=discrepancy,
            noise_variance=0.01,
            log_prior=lambda theta: -theta.square().sum(),
        )[0]
        for result in (linear, quadratic)
    ]
    draws = [
        x.new_tensor([[0.9], [1.1]]),
        x.new_tensor([[1.0, 0.9], [1.0, 1.1], [1.0, 1.0]]),
    ]
    probabilities = x.new_tensor([0.4, 0.6])
    base = torch.randn(64, 1, dtype=x.dtype, generator=torch.Generator().manual_seed(17))
    acq = make_model_discrimination_information_gain(problems, draws, probabilities, 0.01, base)
    torch.testing.assert_close(acq.weights, x.new_full((5,), 0.2))
    assert torch.equal(acq.groups, torch.tensor([0, 0, 1, 1, 1]))
    query = x.new_tensor([[[0.0]], [[1.0]]]).requires_grad_()
    means, covariances = acq.prediction(query)
    expected = gaussian_mixture_information_gain(
        means, covariances, base, weights=acq.weights, groups=acq.groups
    )
    scores = acq(query)
    torch.testing.assert_close(scores, expected)
    assert scores[1] > scores[0] + 0.3
    assert torch.isfinite(torch.autograd.grad(scores.sum(), query)[0]).all()
    optimize = create_optimizer("sobol", raw_samples=32, seed=17)
    point, value = optimize(acq, x.new_tensor([[0.0], [1.0]]), q=1)
    assert point.item() > 0.5
    assert torch.isfinite(value).all()

    log_weights = update_gaussian_hypothesis_log_weights(
        acq.weights.log(), x.new_tensor([2.0]), means[1], covariances[1]
    )
    assert log_weights[acq.groups == 1].exp().sum() > probabilities[1]
