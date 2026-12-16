"""Cross-phase physical ensemble, coordinate and exact GP regression."""

import torch
from botorch.acquisition.analytic import UpperConfidenceBound
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import RBFKernel

import robotorchan.physics as physics
from robotorchan.acquisition.active_learning.epig import qJointExpectedPredictiveInformationGain
from robotorchan.models import create_model
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.physics import (
    AffinePhysicalLaw,
    ExternalPhysicsEnsemble,
    GaussianCalibration,
    PhysicalCovarianceKernel,
    PhysicalLinearDynamics,
    PhysicalParameter,
    PhysicsMean,
    autoregressive_fidelity_kernel,
    calibration_laplace,
    condition_gaussian_equalities,
    ensemble_assimilation,
    fit_calibration_map,
    make_physics_transforms,
    physical_trajectory_forecast,
)
from robotorchan.temporal.forecast import joint_forecast


def test_external_physical_prior_affine_coordinates_and_native_decisions():
    x = torch.tensor([[10.0], [14.0], [20.0]], dtype=torch.double)
    y = 2 * x + 0.1 * x.sin()
    noise = torch.full_like(y, 0.04)

    def predict(u):
        baseline = 2 * u
        return torch.stack((baseline - 0.1 * u, baseline, baseline + 0.1 * u), dim=-3)

    external = ExternalPhysicsEnsemble(predict)
    coordinates, input_transform, outcome_transform = make_physics_transforms(x, y)
    residual = RBFKernel()
    residual.lengthscale = 0.4
    model = create_model(
        "SingleTaskGP",
        train_X=x,
        train_Y=y,
        train_Yvar=noise,
        mean_module=PhysicsMean(external.physical_mean, coordinates=coordinates),
        covar_module=PhysicalCovarianceKernel(external.physical_covariance, coordinates=coordinates)
        + residual,
        input_transform=input_transform,
        outcome_transform=outcome_transform,
    ).eval()

    def covariance(a, b):
        za = (a - coordinates.input_offset) / coordinates.input_scale
        zb = (b - coordinates.input_offset) / coordinates.input_scale
        return (
            external.physical_covariance(a, b)
            + coordinates.output_scale.square() * residual(za, zb).to_dense()
        )

    query = x.new_tensor([[12.0], [18.0], [22.0]]).requires_grad_()
    k = covariance(x, x) + torch.diag(noise.squeeze(-1))
    cross = covariance(query, x)
    expected_mean = external.physical_mean(query) + (
        cross @ torch.linalg.solve(k, y - external.physical_mean(x).unsqueeze(-1))
    ).squeeze(-1)
    expected_covariance = covariance(query, query) - cross @ torch.linalg.solve(k, cross.mT)
    posterior = model.posterior(query)
    torch.testing.assert_close(posterior.mean.squeeze(-1), expected_mean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        posterior.mvn.covariance_matrix, expected_covariance, atol=1e-6, rtol=1e-6
    )
    gradient = torch.autograd.grad(posterior.mean.sum(), query)[0]
    assert torch.isfinite(gradient).all()
    candidate, value = optimize_acqf(
        UpperConfidenceBound(model, beta=0.2),
        x.new_tensor([[10.0], [22.0]]),
        q=1,
        optimizer="sobol",
        raw_samples=16,
        seed=17,
    )
    assert candidate.shape == (1, 1)
    assert ((candidate >= 10) & (candidate <= 22)).all()
    assert torch.isfinite(value).all()


def test_calibration_uncertainty_to_external_physical_gp():
    # Infer a physical slope from a calibration set independent of GP training.
    x = torch.tensor([[0.2], [0.4], [0.8]], dtype=torch.double)
    y = 2 * x.squeeze(-1)
    noise = 0.04

    def physical(u, theta):
        return theta[0] * u.squeeze(-1)

    def discrepancy(a, b, theta):
        return a.new_zeros((a.shape[0], b.shape[0]))

    problem = GaussianCalibration(
        x, y, physical, discrepancy, noise, lambda theta: -0.5 * theta.square().sum()
    )
    result = fit_calibration_map(problem, x.new_zeros(1))
    distribution = calibration_laplace(problem, result.mode)
    precision = 1 + x.square().sum() / noise
    expected_mean = (x.squeeze(-1) * y).sum() / noise / precision
    torch.testing.assert_close(result.mode.squeeze(), expected_mean, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(distribution.variance.squeeze(), precision.reciprocal())

    # Three deterministic members reproduce the unbiased sample covariance.
    # This is a moment construction, not independent posterior sampling.
    slopes = distribution.mean + distribution.variance.sqrt() * x.new_tensor([-1.0, 0.0, 1.0])

    def predict(u):
        return u.unsqueeze(-3) * slopes.reshape(3, 1, 1)

    external = ExternalPhysicsEnsemble(predict)
    query = x.new_tensor([[0.3], [0.9]])
    torch.testing.assert_close(
        external.physical_mean(query), expected_mean * query.squeeze(-1), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        external.physical_covariance(query, query), query @ query.mT / precision
    )

    train_x = x.new_tensor([[0.1], [0.6]])
    train_y = 2 * train_x + 0.03 * train_x.sin()
    gp = create_model(
        "SingleTaskGP",
        train_X=train_x,
        train_Y=train_y,
        train_Yvar=torch.full_like(train_y, noise),
        mean_module=PhysicsMean(external.physical_mean),
        covar_module=PhysicalCovarianceKernel(external.physical_covariance) + RBFKernel(),
        outcome_transform=None,
    ).eval()
    prior = gp.covar_module(query).to_dense().diagonal()
    posterior = gp.posterior(query)
    assert torch.isfinite(posterior.mean).all()
    assert (posterior.variance.squeeze(-1) < prior).all()


def test_assimilated_physical_dynamics_and_joint_forecast():
    # Linear augmented state: position and a static uncertain velocity.
    times = torch.tensor([0.0, 0.4, 1.0], dtype=torch.double)
    dynamics = PhysicalLinearDynamics(
        times.new_tensor([[0.0, 1.0], [0.0, 0.0]]),
        times.new_zeros((2, 2)),
        times.new_tensor([[1.0, 0.0]]),
    )
    initial = times.new_tensor([0.0, 0.8])
    covariance = times.new_tensor([[0.2, 0.05], [0.05, 0.3]])
    observations = times.new_tensor([[0.1], [float("nan")], [1.1]])
    noise = times.new_tensor([[0.04]])
    result = ensemble_assimilation(
        times,
        observations,
        initial,
        covariance,
        transition=lambda state, t0, t1: dynamics.discretize(t1 - t0)[0] @ state,
        observation=lambda state, t: dynamics.H @ state,
        process_covariance=lambda state, t0, t1: dynamics.discretize(t1 - t0)[1],
        observation_covariance=noise,
    )

    # Independent analytic conditioning of the initial augmented state.
    design = times.new_tensor([[1.0, 0.0], [1.0, 1.0]])
    cross = covariance @ design.mT
    innovation = design @ cross + noise[0, 0] * torch.eye(2, dtype=times.dtype)
    gain = torch.linalg.solve(innovation, cross.mT).mT
    mean = initial + gain @ (observations[[0, 2], 0] - design @ initial)
    cov = covariance - gain @ cross.mT
    transition, _ = dynamics.discretize(times[-1])
    filtered_mean = transition @ mean
    filtered_covariance = transition @ cov @ transition.mT
    torch.testing.assert_close(result.filtered_mean[-1], filtered_mean)
    torch.testing.assert_close(result.filtered_covariance[-1], filtered_covariance)

    # Paired deterministic sigma points preserve state/parameter correlation.
    root = torch.linalg.cholesky(filtered_covariance)
    offsets = 2**0.5 * root.mT
    paired = filtered_mean + torch.cat((offsets, -offsets))
    future = times.new_tensor([1.0, 1.5, 2.2])
    forecast = physical_trajectory_forecast(
        lambda t, state, theta: theta,
        future,
        paired[:, :1],
        paired[:, 1:],
    )
    expected_mean, expected_cov = dynamics.joint_moments(future, filtered_mean, filtered_covariance)
    torch.testing.assert_close(forecast.mean, expected_mean)
    torch.testing.assert_close(forecast.variance.squeeze(-1), expected_cov.diagonal())
    assert forecast.samples.shape == (4, 3, 1)
    centered = forecast.samples.squeeze(-1) - forecast.mean.squeeze(-1)
    torch.testing.assert_close(centered.mT @ centered / 4, expected_cov)

    # An empirical model uses unbiased sample covariance, unlike cubature.
    def predict(u):
        elapsed = u.unsqueeze(-3) - future[0]
        return paired[:, :1].reshape(4, 1, 1) + elapsed * paired[:, 1:].reshape(4, 1, 1)

    external = ExternalPhysicsEnsemble(predict)
    native = joint_forecast(external, future.unsqueeze(-1))
    torch.testing.assert_close(native.mean, forecast.mean)
    torch.testing.assert_close(native.variance, forecast.variance * (4 / 3))
    torch.testing.assert_close(
        external.physical_covariance(future.unsqueeze(-1), future.unsqueeze(-1)),
        expected_cov * (4 / 3),
    )


def test_multifidelity_physical_boundary_and_target_information():
    # Structural zero boundary at both fidelities, not a virtual observation.
    def predict(u):
        shape = u[..., :1] * (1 - u[..., :1])
        return torch.stack((0.8 * shape, shape, 1.2 * shape), dim=-3)

    external = ExternalPhysicsEnsemble(predict)

    def law(u):
        return (1 + 0.25 * u[..., 1]) * external.physical_mean(u)

    def boundary_covariance(a, b, diag=False):
        return external.physical_covariance(a, b, diag=diag)

    kernel = autoregressive_fidelity_kernel(
        [
            PhysicalCovarianceKernel(boundary_covariance),
            PhysicalCovarianceKernel(boundary_covariance),
        ],
        [1.25],
        fidelity_dim=1,
    )
    x = torch.tensor([[0.2, 0.0], [0.5, 0.0], [0.8, 1.0]], dtype=torch.double)
    y = law(x).unsqueeze(-1) + 0.01
    model = create_model(
        "SingleTaskGP",
        train_X=x,
        train_Y=y,
        train_Yvar=torch.full_like(y, 0.002),
        mean_module=PhysicsMean(law),
        covar_module=kernel,
        outcome_transform=None,
    ).eval()
    boundary = x.new_tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    posterior = model.posterior(boundary)
    torch.testing.assert_close(posterior.mean, torch.zeros_like(posterior.mean))
    torch.testing.assert_close(
        posterior.mvn.covariance_matrix, x.new_zeros((4, 4)), atol=1e-12, rtol=0
    )

    target = x.new_tensor([[0.25, 1.0], [0.5, 1.0], [0.75, 1.0]])
    candidates = x.new_tensor([[[0.5, 0.0]], [[0.5, 1.0]]])
    information = qJointExpectedPredictiveInformationGain(
        model, target_X=target, observation_noise=0.002
    )
    scores = information(candidates)
    assert scores.shape == (2,)
    assert torch.isfinite(scores).all()
    assert (scores >= 0).all()

    # Finite equality conditioning is a separate operation from the structural boundary.
    joint = model.posterior(target)
    mean = joint.mean.squeeze(-1)
    cov = joint.mvn.covariance_matrix
    matrix = x.new_tensor([[0.0, 1.0, 0.0]])
    fixed_mean, fixed_cov = condition_gaussian_equalities(mean, cov, matrix, x.new_tensor([0.3]))
    torch.testing.assert_close(matrix @ fixed_mean, x.new_tensor([0.3]))
    torch.testing.assert_close(matrix @ fixed_cov, x.new_zeros((1, 3)), atol=1e-12, rtol=0)

    candidate, score = optimize_acqf(
        UpperConfidenceBound(model, beta=0.2),
        x.new_tensor([[0.0, 0.0], [1.0, 1.0]]),
        q=1,
        fixed_features={1: 1.0},
        optimizer="sobol",
        raw_samples=16,
        seed=23,
    )
    assert candidate.shape == (1, 2)
    assert candidate[0, 1] == 1
    assert torch.isfinite(score).all()


def test_physical_gp_state_round_trip_and_sequential_conditioning():
    x = torch.tensor([[0.1], [0.3], [0.6]], dtype=torch.double)
    y = 2 * x + 0.05 * x.sin()
    extra_x = x.new_tensor([[0.8]])
    extra_y = 2 * extra_x + 0.05 * extra_x.sin()
    query = x.new_tensor([[0.2], [0.7], [0.9]])

    def predict(u):
        return torch.stack((0.9 * u, u, 1.1 * u), dim=-3)

    def build(train_x, train_y, slope):
        external = ExternalPhysicsEnsemble(predict)
        law = AffinePhysicalLaw(
            external.physical_mean,
            scale=PhysicalParameter(x.new_tensor(slope), trainable=True, lower=0.0),
        )
        return create_model(
            "SingleTaskGP",
            train_X=train_x,
            train_Y=train_y,
            train_Yvar=torch.full_like(train_y, 0.01),
            mean_module=PhysicsMean(law),
            covar_module=PhysicalCovarianceKernel(external.physical_covariance) + RBFKernel(),
            outcome_transform=None,
        ).eval()

    model = build(x, y, 1.8)
    model.mean_module.physical_model.scale.set_value(2.0)
    original = model.posterior(query)
    restored = build(x, y, 1.0)
    restored.load_state_dict(model.state_dict())
    prediction = restored.posterior(query)
    torch.testing.assert_close(prediction.mean, original.mean)
    torch.testing.assert_close(prediction.mvn.covariance_matrix, original.mvn.covariance_matrix)
    torch.testing.assert_close(restored.mean_module.physical_model.scale.value, x.new_tensor(2.0))

    conditioned = restored.condition_on_observations(
        X=extra_x, Y=extra_y, noise=torch.full_like(extra_y, 0.01)
    )
    rebuilt = build(torch.cat((x, extra_x)), torch.cat((y, extra_y)), 2.0)
    rebuilt.load_state_dict(model.state_dict())
    actual = conditioned.posterior(query)
    expected = rebuilt.posterior(query)
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.mvn.covariance_matrix, expected.mvn.covariance_matrix)
    assert (actual.variance <= original.variance + 1e-9).all()
    torch.testing.assert_close(restored.raw_train_X, x)
    torch.testing.assert_close(conditioned.raw_train_X, x)

    sampler = SobolQMCNormalSampler(torch.Size([3]), seed=17)
    fantasy = restored.fantasize(extra_x, sampler=sampler)
    assert fantasy.posterior(query).mean.shape == (3, 3, 1)


def test_physics_public_exports_are_unique_and_callable():
    # Public namespace smoke test, not a guarantee of arbitrary compositions.
    names = physics.__all__
    assert names
    assert len(names) == len(set(names))
    for name in names:
        assert not name.startswith("_")
        assert callable(getattr(physics, name)), name
