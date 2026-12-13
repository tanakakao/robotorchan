import torch

from robotorchan.models import SingleTaskGP, SingleTaskVariationalGP
from robotorchan.models.temporal.streaming import StreamingVariationalGP
from robotorchan.physics import PhysicsMean, physical_rate_forecast
from robotorchan.temporal import joint_forecast, make_spatiotemporal_kernel


def test_rate_forecast_matches_euler_and_preserves_initial_state():
    times = torch.tensor([0.0, 0.1, 0.3, 0.6], dtype=torch.double)
    x = times.new_tensor([[0.0, 0.0], [0.1, 0.1], [0.3, 0.3]])
    y = torch.ones_like(x[:, :1])
    model = SingleTaskGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=PhysicsMean(lambda z: torch.ones_like(z[..., 0])),
        outcome_transform=None,
    )
    model.eval()
    initial = times.new_zeros(1)
    forecast = physical_rate_forecast(model, initial, times)
    torch.testing.assert_close(forecast.mean[:, 0], times)
    torch.manual_seed(17)
    sampled = physical_rate_forecast(model, initial, times, num_samples=12)
    assert sampled.samples.shape == (12, 4, 1)
    torch.testing.assert_close(sampled.samples[:, 0], initial.expand(12, 1))
    assert torch.isfinite(sampled.samples).all()
    assert (sampled.variance[1:] > 0).all()


def test_physical_streaming_chunk_equivalence():
    torch.manual_seed(21)
    x = torch.linspace(0, 1, 10, dtype=torch.double).unsqueeze(-1)

    def law(z):
        return torch.exp(-z[..., 0])

    y = law(x).unsqueeze(-1) + 0.05 * x.sin()
    model = SingleTaskVariationalGP(
        x[:4],
        y[:4],
        mean_module=PhysicsMean(law),
        inducing_points=x[:4].clone(),
        learn_inducing_points=False,
        outcome_transform=None,
    )
    model.fit(epochs=3)
    sequential, batch = StreamingVariationalGP(model), StreamingVariationalGP(model)
    sequential.append_observations(x[4:7], y[4:7])
    sequential.append_observations(x[7:], y[7:])
    batch.append_observations(x[4:], y[4:])
    query = x.new_tensor([[1.1], [1.2]])
    torch.testing.assert_close(sequential.mean_module(query), law(query))
    actual, expected = sequential.posterior(query), batch.posterior(query)
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.mvn.covariance_matrix, expected.mvn.covariance_matrix)
    assert torch.isfinite(actual.mean).all()


def test_spatiotemporal_physical_mean_joint_prediction():
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 1.0]], dtype=torch.double)

    def law(z):
        return torch.exp(-z[..., 0]) * (1 + z[..., 1])

    y = law(x).unsqueeze(-1)
    model = SingleTaskGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=PhysicsMean(law),
        covar_module=make_spatiotemporal_kernel(time_dim=0, spatial_dims=(1,)),
        outcome_transform=None,
    )
    model.eval()
    query = x.new_tensor([[0.7, 0.2], [1.0, 0.8]])
    forecast = joint_forecast(model, query, num_samples=4)
    torch.testing.assert_close(forecast.mean[:, 0], law(query))
    assert forecast.samples.shape == (4, 2, 1)
    assert (forecast.variance > 0).all()
