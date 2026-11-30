import pytest
import torch
from gpytorch.kernels import MaternKernel, RBFKernel

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal import (
    LongFormatMultiOutputGP,
    MultiOutputStateSpaceMaternGP,
    StateSpaceMaternGP,
    StreamingVariationalGP,
    make_temporal_svgp,
)
from robotorchan.temporal import joint_forecast, make_lmc_kernel, recursive_forecast


def test_fitted_lmc_recursive_forecast():
    torch.manual_seed(12)
    x = torch.rand(10, 2, dtype=torch.double)
    y = torch.stack((x[:, 0].sin(), x[:, 0].sin() + 0.2 * x[:, 1]), dim=-1)
    task_ids = x.new_tensor([0.0, 1.0])
    long_x = torch.cat(
        (x[:, None, :].expand(-1, 2, -1), task_ids.expand(len(x), -1).unsqueeze(-1)),
        dim=-1,
    ).reshape(-1, 3)
    kernel = make_lmc_kernel(
        [RBFKernel(active_dims=(0, 1)), MaternKernel(active_dims=(0, 1))],
        num_tasks=2,
        task_dim=2,
    ).double()
    base = SingleTaskGP(long_x, y.reshape(-1, 1), covar_module=kernel)
    base.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    model = LongFormatMultiOutputGP(base, task_ids).eval().requires_grad_(False)
    with torch.no_grad():
        result = recursive_forecast(
            model, y[:4], steps=3, response_lags=[0], num_samples=32, sample_batch_size=8
        )
        expected = model.posterior(y[3:4], observation_noise=True).mean
        plug = recursive_forecast(model, y[:4], steps=3, response_lags=[0])
    assert result.samples.shape == (32, 3, 2)
    assert torch.isfinite(result.samples).all()
    torch.testing.assert_close(plug.mean[:1], expected)


@pytest.mark.parametrize("family", ["state", "multi_state", "svgp", "streaming"])
def test_joint_forecast_model_family(family):
    torch.manual_seed(12)
    x = torch.linspace(0, 0.7, 12, dtype=torch.double)[:, None]
    y = (5 * x).sin()
    future = x.new_tensor([[0.75], [0.86], [1.0]])
    if family == "state":
        model = StateSpaceMaternGP(x, y)
        model.fit(steps=3)
    elif family == "multi_state":
        model = MultiOutputStateSpaceMaternGP(x, torch.cat((y, y.cos()), dim=-1))
        model.fit(steps=3)
    else:
        model = make_temporal_svgp(x, y, num_inducing=4)
        model.fit(epochs=3)
        if family == "streaming":
            model = StreamingVariationalGP(model)
            model.append_observations(future[:1], (5 * future[:1]).sin())
            future = future[1:]
    model.eval().requires_grad_(False)
    with torch.no_grad():
        result = joint_forecast(model, future, num_samples=32, observation_noise=True)
        p = model.posterior(future, observation_noise=True)
    torch.testing.assert_close(result.mean, p.mean)
    torch.testing.assert_close(result.variance, p.variance)
    assert result.samples.shape == (32, len(future), model.num_outputs)
    assert torch.isfinite(result.samples).all()


def test_recursive_batches_and_long_horizon():
    torch.manual_seed(12)
    x = torch.linspace(0, 1, 12, dtype=torch.double)[:, None]
    model = SingleTaskGP(x, x.sin(), outcome_transform=None).eval().requires_grad_(False)
    with torch.no_grad():
        result = recursive_forecast(
            model, x[:4], steps=24, response_lags=[0], num_samples=17, sample_batch_size=5
        )
    assert result.samples.shape == (17, 24, 1)
    assert torch.isfinite(result.samples).all()
    torch.testing.assert_close(result.mean, result.samples.mean(0))
    torch.testing.assert_close(result.variance, result.samples.var(0, unbiased=False))
    with pytest.raises(ValueError, match="sample_batch_size"):
        recursive_forecast(model, x[:4], steps=2, response_lags=[0], sample_batch_size=0)
