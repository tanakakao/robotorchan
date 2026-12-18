import pytest
import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal.forecast import ForecastResult
from robotorchan.temporal.forecasting.recursive import recursive_forecast
from robotorchan.temporal.forecasting.scenarios import recursive_scenario_forecast
from robotorchan.temporal.forecasting.validation import rolling_forecast_backtest


class CorrelatedGaussian(Model):
    @property
    def num_outputs(self):
        return 2

    def __init__(self, layout):
        super().__init__()
        self.layout = layout

    def posterior(self, X, **kwargs):
        q = X.shape[-2]
        task = X.new_tensor([[1.0, 0.7], [0.7, 1.5]])
        time = X.new_full((q, q), 0.6) + 0.4 * torch.eye(q, dtype=X.dtype)
        cov = torch.kron(time, task) if self.layout == "point_major" else torch.kron(task, time)
        cov = cov.expand(*X.shape[:-2], 2 * q, 2 * q)
        mean = X.new_zeros(*X.shape[:-1], 2)
        return GPyTorchPosterior(
            MultitaskMultivariateNormal(mean, cov, interleaved=self.layout == "point_major")
        )


@pytest.mark.parametrize("layout", ["point_major", "output_major"])
def test_correlated_recursive_covariance(layout):
    torch.manual_seed(11)
    history = torch.zeros(3, 2, dtype=torch.double)
    model = CorrelatedGaussian(layout)
    result = recursive_forecast(
        model, history, steps=3, response_lags=[0], num_samples=4096, covariance_layout=layout
    )
    expected = model.posterior(history).distribution.covariance_matrix
    if layout == "output_major":
        order = torch.arange(6).reshape(2, 3).T.flatten()
        expected = expected[order][:, order]
    torch.testing.assert_close(
        torch.cov(result.samples.flatten(1).T), expected, atol=0.09, rtol=0.1
    )


def test_recursive_scenario_single_weight():
    torch.manual_seed(21)
    x = torch.rand(12, 2, dtype=torch.double)
    model = SingleTaskGP(x, x.sum(-1, keepdim=True)).eval()
    history = x[:3, :1]
    scenarios = torch.stack((x[:3, 1:], x[3:6, 1:]))
    result = recursive_scenario_forecast(
        model, history, scenarios, response_lags=[0], weights=x.new_tensor([1.0, 0.0])
    )
    assert result.samples.shape == (256, 3, 1)
    p = model.posterior(torch.cat((history[-1:], scenarios[0, :1]), dim=-1), observation_noise=True)
    torch.testing.assert_close(result.mean[:1], p.mean, atol=0.15, rtol=0.1)


def test_backtest_masks_unavailable_labels_and_preserves_origins():
    t = torch.arange(10, dtype=torch.double)
    y = t[:, None].clone()
    available = t.clone()
    available[3] = 7
    seen = []

    def predict(times, history, future):
        seen.append((times.clone(), history.clone(), future.clone()))
        mean = history[-1:].expand(len(future), -1)
        return ForecastResult(mean, torch.ones_like(mean))

    result = rolling_forecast_backtest(
        t, y, origins=[4, 7], horizons=2, predictor=predict, available_times=available
    )
    assert torch.isnan(seen[0][1][3]).all()
    assert seen[1][1][3].item() == 3
    assert seen[0][0][-1].item() == 4
    assert seen[0][2].tolist() == [5, 6]
    assert result.targets[:, :, 0].tolist() == [[5, 6], [8, 9]]
    assert result.metrics.count.tolist() == [[2], [2]]
