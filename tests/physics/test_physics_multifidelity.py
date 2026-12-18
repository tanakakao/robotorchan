import pytest
import torch
from gpytorch.kernels import RBFKernel

from robotorchan.models import (
    MixedSingleTaskMultiFidelityGP,
    SingleTaskGP,
    SingleTaskMultiFidelityGP,
)
from robotorchan.physics import (
    AutoregressiveFidelityLoading,
    FidelityBias,
    GaussianCalibration,
    PhysicalParameter,
    PhysicsMean,
    autoregressive_fidelity_kernel,
    calibration_laplace,
    calibration_predictive_moments,
    fit_calibration_map,
)


@pytest.mark.parametrize("linear_truncated", [True, False])
def test_multifidelity_physics_mean(linear_truncated):
    x = torch.tensor([[0.1, 0.2], [0.5, 0.5], [0.9, 1.0]], dtype=torch.double)

    def physical(inputs):
        return inputs[..., 0] + 0.3 * (1 - inputs[..., 1])

    mean = PhysicsMean(physical)
    y = physical(x).unsqueeze(-1)
    model = SingleTaskMultiFidelityGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        data_fidelities=[1],
        linear_truncated=linear_truncated,
        mean_module=mean,
        outcome_transform=None,
    )
    assert model.mean_module is mean
    model.eval()
    query = x.new_tensor([[0.2, 1.0], [0.8, 0.4]]).requires_grad_()
    posterior = model.posterior(query)
    torch.testing.assert_close(posterior.mean.squeeze(-1), physical(query))
    assert torch.isfinite(posterior.variance).all()
    gradient = torch.autograd.grad(posterior.mean.sum(), query)[0]
    torch.testing.assert_close(gradient, x.new_tensor([[1.0, -0.3], [1.0, -0.3]]))


def test_mixed_multifidelity_physics_mean():
    x = torch.tensor([[0.1, 0.0, 0.2], [0.5, 1.0, 0.5], [0.9, 0.0, 1.0]], dtype=torch.double)

    def physical(inputs):
        return inputs[..., 0] + inputs[..., 1] * 0.2 + (1 - inputs[..., 2]) * 0.3

    mean = PhysicsMean(physical)
    y = physical(x).unsqueeze(-1)
    model = MixedSingleTaskMultiFidelityGP(
        x,
        y,
        cat_dims=[1],
        data_fidelities=[2],
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=mean,
        outcome_transform=None,
    )
    assert model.mean_module is mean
    model.eval()
    query = x.new_tensor([[0.2, 1.0, 1.0], [0.8, 0.0, 0.4]])
    torch.testing.assert_close(model.posterior(query).mean.squeeze(-1), physical(query))


def test_fidelity_bias_vanishes_at_target():
    x = torch.tensor([[0.2, 0.0], [0.2, 0.5], [0.2, 1.0]], dtype=torch.double)
    law = FidelityBias(
        lambda u: u[..., 0],
        lambda u: torch.ones_like(u[..., 0]) * 2,
        fidelity_dim=1,
        power=2,
    )
    torch.testing.assert_close(law(x), x.new_tensor([2.2, 0.7, 0.2]))


def test_autoregressive_fidelity_covariance():
    x = torch.tensor([[0.2, 0.0], [0.2, 1.0], [0.2, 2.0]], dtype=torch.double)
    kernels = [RBFKernel(active_dims=[0]) for _ in range(3)]
    kernel = autoregressive_fidelity_kernel(kernels, [2.0, -0.5], fidelity_dim=1).double()
    loading = x.new_tensor([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [-1.0, -0.5, 1.0]])
    expected = loading @ loading.mT
    actual = kernel(x).to_dense()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kernel(x, diag=True), expected.diagonal())
    assert torch.linalg.eigvalsh(actual).min() > 0
    batch = x.expand(2, -1, -1)
    torch.testing.assert_close(kernel(batch).to_dense(), expected.expand(2, -1, -1))


def test_fidelity_loading_rejects_fractional_levels():
    loading = AutoregressiveFidelityLoading(0, [1.0], fidelity_dim=-1)
    with pytest.raises(ValueError, match="integer fidelity"):
        loading(torch.tensor([[0.0, 0.5]]))


def test_trainable_transition_and_native_gp():
    x = torch.tensor([[0.1, 0.0], [0.5, 1.0], [0.9, 1.0]], dtype=torch.double)
    y = x[:, :1].square()
    transition = PhysicalParameter(x.new_tensor(0.8), trainable=True)
    kernel = autoregressive_fidelity_kernel(
        [RBFKernel(active_dims=[0]), RBFKernel(active_dims=[0])],
        [transition],
        fidelity_dim=1,
    )
    model = SingleTaskGP(
        x, y, train_Yvar=torch.full_like(y, 0.01), covar_module=kernel, outcome_transform=None
    )
    model.train()
    loss = -model.make_mll()(model(x), y.squeeze(-1))
    loss.backward()
    assert transition.raw_value.grad is not None
    assert torch.isfinite(transition.raw_value.grad)
    assert transition.raw_value.grad.abs() > 0
    model.eval()
    posterior = model.posterior(x.new_tensor([[0.3, 1.0]]))
    assert torch.isfinite(posterior.mean).all()
    assert (posterior.variance > 0).all()


def test_design_dependent_fidelity_loading():
    x = torch.tensor([[0.2, 0.0], [0.7, 1.0], [0.2, 1.0]], dtype=torch.double)
    k0, k1 = RBFKernel(active_dims=[0]).double(), RBFKernel(active_dims=[0]).double()

    def scale(u):
        return 1 + u[..., 0].square()

    kernel = autoregressive_fidelity_kernel([k0, k1], [scale], fidelity_dim=1)
    high = x[:, 1]
    weights = torch.where(high == 1, scale(x), torch.ones_like(high))
    expected = k0(x).to_dense() * weights[:, None] * weights[None, :]
    expected = expected + k1(x).to_dense() * high[:, None] * high[None, :]
    torch.testing.assert_close(kernel(x).to_dense(), expected)
    torch.testing.assert_close(kernel(x, diag=True), expected.diagonal())
    assert torch.linalg.eigvalsh(expected).min() > 0


def test_multifidelity_calibration_analytic_posterior():
    x = torch.tensor([[0.1, 0.0], [0.4, 0.0], [0.2, 1.0], [0.8, 1.0]], dtype=torch.double)
    y = x[:, 0] * 2 + 0.3 * (1 - x[:, 1])
    k0, k1 = RBFKernel(active_dims=[0]).double(), RBFKernel(active_dims=[0]).double()
    kernel = autoregressive_fidelity_kernel([k0, k1], [0.8], fidelity_dim=1)

    def features(inputs):
        return torch.stack((inputs[:, 0], 1 - inputs[:, 1]), dim=-1)

    def mean(inputs, theta):
        return features(inputs) @ theta

    def covariance(left, right, theta):
        return kernel(left, right).to_dense().detach()

    problem = GaussianCalibration(
        x, y, mean, covariance, 0.01, lambda theta: -0.5 * theta.square().sum()
    )
    design = features(x)
    cov = covariance(x, x, None) + 0.01 * torch.eye(len(x), dtype=x.dtype)
    precision = torch.eye(2, dtype=x.dtype) + design.mT @ torch.linalg.solve(cov, design)
    expected = torch.linalg.solve(precision, design.mT @ torch.linalg.solve(cov, y))
    result = fit_calibration_map(problem, x.new_zeros(2))
    torch.testing.assert_close(result.mode, expected, atol=1e-5, rtol=1e-5)
    posterior = calibration_laplace(problem, result.mode)
    torch.testing.assert_close(posterior.covariance_matrix, torch.linalg.inv(precision))
    query = x.new_tensor([[0.3, 1.0], [0.6, 1.0]])
    draws = torch.stack((result.mode - 0.1, result.mode + 0.1))
    moments = calibration_predictive_moments(
        lambda theta: problem.conditional_prediction(query, theta), draws
    )
    assert moments.mean.shape == (2,)
    assert (moments.covariance_matrix.diagonal() > 0).all()
    assert moments.parameter_covariance.diagonal().sum() > 0


def test_physics_mixed_fidelity_model_with_joint_constrained_optimizer():
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.sampling.normal import SobolQMCNormalSampler

    from robotorchan.optim import CandidateConstraints, MixedVariableSpace, optimize_acqf
    from robotorchan.optim.constraints.evaluation import candidate_is_feasible

    x = torch.tensor(
        [[0.1, 0, 0.5], [0.4, 1, 1.0], [0.7, 0, 1.0], [0.9, 1, 0.5]],
        dtype=torch.double,
    )

    def physical(inputs):
        return inputs[..., 0] + 0.2 * inputs[..., 1] + 0.3 * (1 - inputs[..., 2])

    y = physical(x).unsqueeze(-1)
    model = MixedSingleTaskMultiFidelityGP(
        x,
        y,
        cat_dims=[1],
        data_fidelities=[2],
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=PhysicsMean(physical),
        outcome_transform=None,
    )
    model.eval()
    acquisition = qLogExpectedImprovement(
        model,
        best_f=y[x[:, 2] == 1].max(),
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=11),
    )
    bounds = x.new_tensor([[0, 0, 0.5], [1, 1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={1: (0, 1)})
    constraints = CandidateConstraints(
        nonlinear_inequality_constraints=((lambda batch: 1.5 - batch[:, 0].sum(), False),)
    )
    candidates, score = optimize_acqf(
        acquisition,
        bounds,
        q=2,
        optimizer="sobol",
        variable_space=space,
        fixed_features={2: 1.0},
        constraints=constraints,
        raw_samples=32,
        seed=19,
    )
    assert candidates.shape == (2, 3)
    assert torch.isin(candidates[:, 1], x.new_tensor([0, 1])).all()
    assert (candidates[:, 2] == 1.0).all()
    assert candidate_is_feasible(candidates.unsqueeze(0), constraints).all()
    assert torch.isfinite(score).all()
    assert torch.isfinite(model.posterior(candidates).mean).all()
