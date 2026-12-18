import torch

from robotorchan.physics.data_assimilation.variational import variational_assimilation
from robotorchan.temporal.particle_filter import bootstrap_particle_filter


def test_variational_window_matches_linear_gaussian_map():
    times = torch.tensor([0.0, 1.0, 3.0], dtype=torch.double)
    observations = times.new_tensor([[2.0], [float("nan")], [8.0]])
    result = variational_assimilation(
        times,
        observations,
        times.new_zeros(1),
        times.new_ones((1, 1)),
        transition=lambda x, t0, t1: x + 2 * (t1 - t0),
        observation=lambda x, t: x,
        observation_covariance=times.new_ones((1, 1)),
    )
    torch.testing.assert_close(result.trajectory[:, 0], 4 / 3 + 2 * times, atol=1e-6, rtol=1e-6)
    assert result.optimization.gradient_norm < 1e-6


def test_single_time_variational_update():
    times = torch.zeros(1, dtype=torch.double)
    result = variational_assimilation(
        times,
        times.new_tensor([[2.0]]),
        times.new_zeros(1),
        times.new_ones((1, 1)),
        transition=lambda x, t0, t1: x,
        observation=lambda x, t: x,
        observation_covariance=times.new_ones((1, 1)),
    )
    torch.testing.assert_close(result.trajectory, times.new_ones((1, 1)))


def test_particle_filter_physical_transition():
    times = torch.tensor([0.0, 1.0, 3.0], dtype=torch.double)
    particles = torch.linspace(-4, 4, 4001, dtype=times.dtype)[:, None]
    observations = (2 * times + 1)[:, None]

    def transition(x, i, generator):
        return x + 2 * (times[i + 1] - times[i])

    def log_prob(x, y, i):
        return -0.5 * ((x - y) / 0.2).square().sum(dim=-1)

    result = bootstrap_particle_filter(
        particles,
        observations,
        transition=transition,
        observation_log_prob=log_prob,
        resample_threshold=0.0,
    )
    torch.testing.assert_close(result.mean, observations, atol=1e-6, rtol=1e-6)
    assert result.covariance[-1, 0, 0] < result.covariance[0, 0, 0]


def test_weak_constraint_matches_joint_gaussian_conditioning():
    times = torch.tensor([0.0, 1.0, 3.0], dtype=torch.double)
    observations = times.new_tensor([[1.0], [float("nan")], [5.0]])
    result = variational_assimilation(
        times,
        observations,
        times.new_zeros(1),
        times.new_ones((1, 1)),
        transition=lambda x, t0, t1: x,
        observation=lambda x, t: x,
        observation_covariance=times.new_ones((1, 1)),
        process_covariance=times.new_ones((1, 1)),
    )
    prior = times.new_tensor([[1, 1, 1], [1, 2, 2], [1, 2, 3]])
    H = times.new_tensor([[1, 0, 0], [0, 0, 1]])
    expected = (
        prior
        @ H.T
        @ torch.linalg.solve(
            H @ prior @ H.T + torch.eye(2, dtype=times.dtype), observations[[0, 2], 0]
        )
    )
    torch.testing.assert_close(result.trajectory[:, 0], expected, atol=1e-5, rtol=1e-5)
    assert result.optimization.gradient_norm < 1e-5
