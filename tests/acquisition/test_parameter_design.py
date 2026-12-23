import pytest
import torch
from torch.distributions import MultivariateNormal

from robotorchan.acquisition import (
    create_acquisition,
    get_acquisition_builder,
    get_acquisition_class,
)
from robotorchan.acquisition.active_learning.parameter_design import (
    gaussian_parameter_information_gain,
    gaussian_parameter_posterior_covariance,
    make_calibration_information_gain,
    qGaussianOptimalDesign,
    qGaussianParameterInformationGain,
)
from robotorchan.configuration import build_component
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.physics.calibration import (
    GaussianCalibration,
    calibration_laplace,
    fit_calibration_map,
)


def test_joint_parameter_information_matches_entropy_reduction():
    sensitivity = torch.tensor(
        [[[1.0, 0.0], [1.0, 1.0]], [[1.0, 0.0], [1.0, 0.0]]],
        dtype=torch.double,
        requires_grad=True,
    )
    prior = sensitivity.new_tensor([[1.0, 0.2], [0.2, 0.5]])
    noise = sensitivity.new_tensor([[0.3, 0.1], [0.1, 0.3]])
    actual = gaussian_parameter_information_gain(sensitivity, prior, noise)
    precision = torch.linalg.inv(prior) + sensitivity.mT @ torch.linalg.solve(noise, sensitivity)
    posterior = torch.linalg.inv(precision)
    expected = 0.5 * (torch.linalg.slogdet(prior)[1] - torch.linalg.slogdet(posterior)[1])
    torch.testing.assert_close(actual, expected)
    assert actual[0] > actual[1]
    assert torch.isfinite(torch.autograd.grad(actual.sum(), sensitivity)[0]).all()


def test_parameter_information_zero_and_invalid_covariance():
    sensitivity = torch.zeros(1, 2, dtype=torch.double)
    prior = torch.eye(2, dtype=sensitivity.dtype)
    noise = sensitivity.new_ones(1, 1)
    torch.testing.assert_close(
        gaussian_parameter_information_gain(sensitivity, prior, noise),
        sensitivity.new_tensor(0.0),
    )
    with pytest.raises(ValueError, match="symmetric"):
        gaussian_parameter_information_gain(
            sensitivity, prior + prior.new_tensor([[0.0, 1.0], [0.0, 0.0]]), noise
        )
    with pytest.raises(ValueError, match="dimensions"):
        gaussian_parameter_information_gain(sensitivity, prior, prior)


def test_parameter_acquisition_joint_pending_and_optimization():
    prior = torch.eye(2, dtype=torch.double)

    def sensitivity(x):
        return torch.cat((torch.ones_like(x), x), dim=-1)

    def covariance(x):
        return 0.1 * torch.eye(x.shape[-2], dtype=x.dtype, device=x.device)

    assert get_acquisition_class("qGaussianParameterInformationGain") is (
        qGaussianParameterInformationGain
    )
    acq = qGaussianParameterInformationGain(prior, sensitivity, covariance)
    factory_acq = create_acquisition(
        "qGaussianParameterInformationGain", prior, sensitivity, covariance
    )
    x = prior.new_tensor([[[0.2], [0.8]], [[0.4], [0.6]]]).requires_grad_()
    assert type(factory_acq) is type(acq)
    torch.testing.assert_close(factory_acq(x), acq(x))
    expected = gaussian_parameter_information_gain(sensitivity(x), prior, covariance(x))
    torch.testing.assert_close(acq(x), expected)
    assert torch.isfinite(torch.autograd.grad(acq(x).sum(), x)[0]).all()
    pending = prior.new_tensor([[0.0]])
    acq.set_X_pending(pending)
    joint = torch.cat((x, pending.expand(2, -1, -1)), dim=-2)
    torch.testing.assert_close(
        acq(x), gaussian_parameter_information_gain(sensitivity(joint), prior, covariance(joint))
    )
    acq.set_X_pending(None)
    candidate, value = optimize_acqf(
        acq,
        prior.new_tensor([[0.0], [1.0]]),
        q=2,
        num_restarts=2,
        raw_samples=16,
        options={"maxiter": 30},
    )
    assert candidate.shape == (2, 1)
    assert ((candidate >= 0) & (candidate <= 1)).all()
    assert torch.isfinite(value).all()


def test_calibration_information_gain_matches_conditioned_linear_gaussian():
    train = torch.tensor([[0.0], [0.5]], dtype=torch.double)
    observed = train.new_tensor([0.2, 0.7])

    def design(x):
        return torch.cat((torch.ones_like(x), x), dim=-1)

    def physical(x, theta):
        return design(x) @ theta

    def kernel(left, right, theta):
        return 0.2 * (-(left - right.mT).square()).exp()

    problem = GaussianCalibration(
        train, observed, physical, kernel, 0.1, lambda t: -0.5 * t.square().sum()
    )
    result = fit_calibration_map(problem, train.new_zeros(2))
    posterior = calibration_laplace(problem, result.mode)
    assert get_acquisition_builder("make_calibration_information_gain") is (
        make_calibration_information_gain
    )
    acq = make_calibration_information_gain(problem, posterior, 0.1)
    factory_acq = create_acquisition("CalibrationInformationGain", problem, posterior, 0.1)
    query = train.new_tensor([[[0.2], [0.9]], [[0.4], [0.6]]]).requires_grad_()
    assert type(factory_acq) is type(acq)
    torch.testing.assert_close(factory_acq(query), acq(query))
    configured = build_component(
        {
            "version": 1,
            "kind": "acquisition",
            "type": "CalibrationInformationGain",
            "params": {
                "calibration": {"$ref": "problem"},
                "parameter_posterior": {"$ref": "posterior"},
                "observation_variance": 0.1,
            },
        },
        references={"problem": problem, "posterior": posterior},
    )
    assert type(configured) is type(acq)
    torch.testing.assert_close(configured(query), acq(query))
    expected = []
    theta = posterior.mean
    train_cov = kernel(train, train, theta) + 0.1 * torch.eye(2, dtype=train.dtype)
    for points in query:
        cross = kernel(train, points, theta)
        sensitivity = design(points) - cross.mT @ torch.linalg.solve(train_cov, design(train))
        noise = kernel(points, points, theta) - cross.mT @ torch.linalg.solve(train_cov, cross)
        noise = noise + (0.1 + 1e-8) * torch.eye(2, dtype=train.dtype)
        expected.append(
            gaussian_parameter_information_gain(sensitivity, posterior.covariance_matrix, noise)
        )
    torch.testing.assert_close(acq(query), torch.stack(expected))
    assert torch.isfinite(torch.autograd.grad(acq(query).sum(), query)[0]).all()
    with torch.no_grad():
        torch.testing.assert_close(acq(query), torch.stack(expected).detach())
    pending = train.new_tensor([[0.3]])
    pending_acq = create_acquisition(
        "CalibrationInformationGain", problem, posterior, 0.1, X_pending=pending
    )
    joint = torch.cat((query, pending.expand(len(query), -1, -1)), dim=-2)
    torch.testing.assert_close(pending_acq(query), acq(joint))
    candidate, score = optimize_acqf(
        acq,
        train.new_tensor([[0.0], [1.0]]),
        q=1,
        optimizer="sobol",
        raw_samples=8,
        seed=5,
    )
    assert candidate.shape == (1, 1)
    assert torch.isfinite(score).all()
    with pytest.raises(ValueError, match="unbatched"):
        make_calibration_information_gain(problem, posterior.expand((2,)), 0.1)


def test_calibration_information_gain_rejects_nonpositive_noise():
    posterior = MultivariateNormal(torch.zeros(1), torch.eye(1))
    with pytest.raises(ValueError, match="positive finite"):
        make_calibration_information_gain(None, posterior, 0.0)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_gaussian_parameter_covariance_matches_precision_update(dtype):
    prior = torch.tensor([[2.0, 0.3], [0.3, 1.0]], dtype=dtype)
    sensitivity = prior.new_tensor(
        [[[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.1], [1.0, 0.9]]]
    ).requires_grad_()
    noise = prior.new_tensor([[0.5, 0.1], [0.1, 0.8]])
    actual = gaussian_parameter_posterior_covariance(sensitivity, prior, noise)
    expected = torch.linalg.inv(
        torch.linalg.inv(prior) + sensitivity.mT @ torch.linalg.solve(noise, sensitivity)
    )
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(torch.autograd.grad(actual.sum(), sensitivity)[0]).all()
    torch.testing.assert_close(
        gaussian_parameter_posterior_covariance(sensitivity[0] * 0, prior, noise), prior
    )
    d = gaussian_parameter_information_gain(sensitivity, prior, noise)
    torch.testing.assert_close(
        d, 0.5 * (torch.linalg.slogdet(prior)[1] - torch.linalg.slogdet(actual)[1])
    )


@pytest.mark.parametrize("criterion", ["a", "e", "c", "g", "i"])
def test_gaussian_optimal_design_criteria_and_pending(criterion):
    prior = torch.tensor([[2.0, 0.3], [0.3, 1.0]], dtype=torch.double)
    x = prior.new_tensor([[[0.1], [0.9]], [[0.5], [0.5]]]).requires_grad_()

    def sensitivity(points):
        return torch.cat((torch.ones_like(points), points), dim=-1)

    def noise(points):
        q = points.shape[-2]
        return 0.2 * torch.eye(q, dtype=points.dtype, device=points.device) + 0.04

    targets = prior.new_tensor([[1.0, 0.0], [1.0, 1.0]])
    weights = prior.new_tensor([1.0, 3.0])
    kwargs = {}
    if criterion == "c":
        kwargs["target_sensitivities"] = targets[1:]
    elif criterion in ("g", "i"):
        kwargs["target_sensitivities"] = targets
    if criterion == "i":
        kwargs["target_weights"] = weights

    def loss(cov):
        if criterion == "a":
            return cov.diagonal(dim1=-2, dim2=-1).sum(-1)
        if criterion == "e":
            return torch.linalg.eigvalsh(cov)[..., -1]
        v = (targets @ cov @ targets.mT).diagonal(dim1=-2, dim2=-1)
        if criterion == "c":
            return v[..., 1]
        if criterion == "g":
            return v.max(dim=-1).values
        return (v * weights).sum(-1) / weights.sum()

    acq = qGaussianOptimalDesign(prior, sensitivity, noise, criterion=criterion, **kwargs)
    pending = prior.new_tensor([[0.2]])
    acq.set_X_pending(pending)
    joint = torch.cat((x, pending.expand(2, -1, -1)), dim=-2)
    s = sensitivity(joint)
    posterior = torch.linalg.inv(
        torch.linalg.inv(prior) + s.mT @ torch.linalg.solve(noise(joint), s)
    )
    torch.testing.assert_close(acq(x), loss(prior) - loss(posterior))
    assert torch.isfinite(torch.autograd.grad(acq(x).sum(), x)[0]).all()
    acq.set_X_pending(None)
    factory = create_acquisition(
        "qGaussianOptimalDesign", prior, sensitivity, noise, criterion=criterion, **kwargs
    )
    torch.testing.assert_close(acq(x), factory(x))


def test_gaussian_optimal_design_validation_and_optimization():
    prior = torch.diag(torch.tensor([2.0, 1.0], dtype=torch.double))

    def sensitivity(x):
        return torch.cat((torch.ones_like(x), x), dim=-1)

    def noise(x):
        return 0.3 * torch.eye(x.shape[-2], dtype=x.dtype, device=x.device)

    with pytest.raises(ValueError, match="criterion"):
        qGaussianOptimalDesign(prior, sensitivity, noise, criterion="d")
    with pytest.raises(ValueError, match="target sensitivities"):
        qGaussianOptimalDesign(prior, sensitivity, noise, criterion="g")
    with pytest.raises(ValueError, match="exactly one"):
        qGaussianOptimalDesign(prior, sensitivity, noise, criterion="c", target_sensitivities=prior)
    with pytest.raises(ValueError, match="positive mass"):
        qGaussianOptimalDesign(
            prior,
            sensitivity,
            noise,
            criterion="i",
            target_sensitivities=prior,
            target_weights=prior.new_zeros(2),
        )
    acq = qGaussianOptimalDesign(prior, sensitivity, noise, criterion="a")
    assert get_acquisition_class("qGaussianOptimalDesign") is qGaussianOptimalDesign
    candidate, score = optimize_acqf(
        acq, prior.new_tensor([[0.0], [1.0]]), q=2, optimizer="sobol", raw_samples=16, seed=5
    )
    assert candidate.shape == (2, 1)
    assert torch.isfinite(score).all()
