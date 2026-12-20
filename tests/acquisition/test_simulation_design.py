import torch
from torch.distributions import MultivariateNormal

from robotorchan.acquisition import (
    qExpectedValueOfSampleInformation,
    qGoalOrientedInformationGain,
    update_hypothesis_log_weights,
)
from robotorchan.acquisition.active_learning.simulation_design import (
    make_simulation_likelihood,
    sample_gaussian_observations,
)


def test_simulation_design_multichannel_joint_observations():
    theta = torch.tensor([[-1.0], [1.0]], dtype=torch.double)

    def simulator(X, parameter):
        response = X[:, 0] * parameter[0]
        mean = torch.stack((response, 2 * response), dim=-1).flatten()
        return MultivariateNormal(mean, covariance_matrix=torch.eye(mean.numel()).to(X))

    likelihood = make_simulation_likelihood(simulator)
    X = theta.new_tensor([[[0.0]], [[3.0]]]).requires_grad_()
    base = torch.randn(32, 2, 2, dtype=theta.dtype, generator=torch.Generator().manual_seed(8))
    acq = qExpectedValueOfSampleInformation(
        likelihood, sample_gaussian_observations, theta, base, utilities=torch.eye(2).to(theta)
    )
    scores = acq(X)
    torch.testing.assert_close(scores[0], theta.new_tensor(0.0))
    assert scores[1] > 0.4
    assert torch.isfinite(torch.autograd.grad(scores.sum(), X)[0]).all()
    goal = qGoalOrientedInformationGain(
        likelihood, sample_gaussian_observations, theta, base, groups=torch.arange(2)
    )
    assert goal(X)[1] > goal(X)[0]
    dist = likelihood(X[1], theta)
    posterior = update_hypothesis_log_weights(theta.new_zeros(2), dist, dist.loc[1].detach())
    assert posterior.exp()[1] > 0.99


def test_simulation_design_joint_time_and_sensor_axes():
    theta = torch.tensor([[1.0], [2.0]], dtype=torch.double)

    def simulator(X, parameter):
        mean = (X[:, 0] * parameter[0]).repeat_interleave(2)
        covariance = torch.eye(mean.numel()).to(X) + 0.1
        return MultivariateNormal(mean, covariance_matrix=covariance)

    likelihood = make_simulation_likelihood(simulator)
    X = theta.new_ones(2, 3, 1)
    dist = likelihood(X, theta)
    assert dist.batch_shape == (2, 2)
    assert dist.event_shape == (6,)
    torch.testing.assert_close(sample_gaussian_observations(dist, theta.new_zeros(2, 6)), dist.loc)
