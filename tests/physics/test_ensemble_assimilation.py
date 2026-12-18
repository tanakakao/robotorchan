import pytest
import torch

from robotorchan.physics.data_assimilation.ensemble import ensemble_assimilation
from robotorchan.physics.data_assimilation.extended_kalman import extended_kalman_filter


@pytest.mark.parametrize("parameters", [None, (1.0, 2.0, 0.0), (0.5, 2.0, 0.0)])
def test_sigma_points_match_linear_filter(parameters):
    times = torch.tensor([0.0, 0.5, 2.0], dtype=torch.double)
    observations = times.new_tensor([[1.0, 2.0], [float("nan"), 1.0], [0.0, 1.0]])
    kwargs = dict(
        transition=lambda x, t0, t1: x * (1 + t1 - t0),
        observation=lambda x, t: x,
        process_covariance=lambda x, t0, t1: torch.diag(x.new_tensor([0.1, 0.2])),
        observation_covariance=times.new_tensor([[1.0, 0.2], [0.2, 1.0]]),
    )
    args = (times, observations, times.new_zeros(2), torch.eye(2, dtype=times.dtype))
    exact = extended_kalman_filter(*args, **kwargs)
    result = ensemble_assimilation(*args, **kwargs, unscented_parameters=parameters)
    torch.testing.assert_close(result.filtered_mean, exact.filtered_mean)
    torch.testing.assert_close(result.filtered_covariance, exact.filtered_covariance)
    assert result.ensembles is None


def test_seeded_ensemble_approximates_scalar_conditioning():
    times = torch.tensor([0.0], dtype=torch.double)
    result = ensemble_assimilation(
        times,
        times.new_tensor([[2.0]]),
        times.new_zeros(1),
        times.new_ones((1, 1)),
        transition=lambda x, t0, t1: x,
        observation=lambda x, t: x,
        process_covariance=lambda x, t0, t1: x.new_zeros((1, 1)),
        observation_covariance=times.new_ones((1, 1)),
        ensemble_size=4096,
        generator=torch.Generator().manual_seed(42),
    )
    torch.testing.assert_close(result.filtered_mean, times.new_ones((1, 1)), atol=0.06, rtol=0)
    torch.testing.assert_close(
        result.filtered_covariance, times.new_full((1, 1, 1), 0.5), atol=0.06, rtol=0
    )
    assert result.ensembles.shape == (1, 4096, 1)


def test_unscented_quadratic_prediction_moments():
    times = torch.tensor([0.0, 1.0], dtype=torch.double)
    result = ensemble_assimilation(
        times,
        times.new_full((2, 1), float("nan")),
        times.new_zeros(1),
        times.new_ones((1, 1)),
        transition=lambda x, t0, t1: x.square(),
        observation=lambda x, t: x,
        process_covariance=lambda x, t0, t1: x.new_zeros((1, 1)),
        observation_covariance=times.new_ones((1, 1)),
        unscented_parameters=(0.5, 2.0, 0.0),
    )
    torch.testing.assert_close(result.filtered_mean[-1], times.new_ones(1))
    torch.testing.assert_close(result.filtered_covariance[-1], times.new_full((1, 1), 2.0))


@pytest.mark.parametrize("method", [extended_kalman_filter, ensemble_assimilation])
@pytest.mark.parametrize(
    "invalid", ["initial_dtype", "initial_nan", "process_shape", "process_inf"]
)
def test_assimilation_rejects_misaligned_or_nonfinite_tensors(method, invalid):
    times = torch.tensor([0.0, 1.0], dtype=torch.double)
    mean = times.new_zeros(1)
    process = times.new_zeros((1, 1))
    if invalid == "initial_dtype":
        mean = mean.float()
    elif invalid == "initial_nan":
        mean = times.new_full((1,), float("nan"))
    elif invalid == "process_shape":
        process = times.new_zeros((2, 2))
    else:
        process = times.new_full((1, 1), float("inf"))
    with pytest.raises(ValueError, match="Expected finite aligned tensor"):
        method(
            times,
            times.new_zeros((2, 1)),
            mean,
            times.new_ones((1, 1)),
            transition=lambda x, t0, t1: x,
            observation=lambda x, t: x,
            process_covariance=lambda x, t0, t1: process,
            observation_covariance=times.new_ones((1, 1)),
        )
