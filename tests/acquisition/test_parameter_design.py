import pytest
import torch

from robotorchan.acquisition.active_learning.parameter_design import (
    gaussian_parameter_information_gain,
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
